from copy import deepcopy
from torch import nn, Tensor, FloatTensor
from torch.nn.functional import pad
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    LogitsProcessor,
    LogitsProcessorList,
    StoppingCriteria,
    StoppingCriteriaList,
) # type: ignore
from typing import Callable, Dict, List, Tuple

import math
import numpy as np
import os
import torch
import torch.nn.functional as F

from .skin_vae_model import SkinVAEModel
from .skin_vae.autoencoders import SkinFSQCVAEModel
from .spec import ModelSpec, ModelInput, VaeInput, TokenRigResult
from .parse_encoder import MAP_MESH_ENCODER, get_mesh_encoder

from ..errors import GenerationError
from ..rig_package.info.asset import Asset
from ..tokenizer.spec import Tokenizer
from ..tokenizer.spec import DetokenizeOutput
from ..tokenizer.parse import get_tokenizer
from ..paths import resolve_model_path

LLM_LOCAL_DIR = resolve_model_path("models/Qwen3-0.6B")

# Number of joints to decode per VAE call. Batching joints collapses the
# per-joint decode loop (one tiny GPU launch each) into a few larger launches.
# Each joint replicates the point-cloud condition once, so this is bounded to
# keep peak VRAM in check; override via SKINTOKENS_DECODE_JOINT_BATCH.
DECODE_JOINT_BATCH = max(1, int(os.environ.get("SKINTOKENS_DECODE_JOINT_BATCH", "8")))
# Rows (joints x points) per call of the VAE's point head, which bounds the
# skin decode's peak VRAM (~16 KiB a row); override via SKINTOKENS_DECODE_POINT_ROWS.
DECODE_POINT_ROWS = max(1, int(os.environ.get("SKINTOKENS_DECODE_POINT_ROWS", "16384")))

# Decoding is fixed to greedy single-beam search (TokenRig.generate sets these);
# passing any of them is a caller bug.
FIXED_DECODING_KWARGS = frozenset({
    "do_sample", "num_beams", "num_return_sequences", "num_samples",
    "top_k", "top_p", "temperature", "repetition_penalty",
})

from .attention import LLM_ATTN_IMPL

class VocabSwitchingLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer: Tokenizer, switch_token_id, eos_token_id, tokens_per_skin, init):
        # make sure all skin tokens > switch_token_id
        self.tokenizer = tokenizer
        self.switch_token_id = switch_token_id
        self.eos_token_id = eos_token_id
        self.tokens_per_skin = tokens_per_skin
        self.init = init
        if isinstance(init, Tensor):
            self.init_ids = init.detach().cpu().numpy().astype(np.int64)
        else:
            self.init_ids = np.asarray(init, dtype=np.int64)
        self._allowed_tokens_cache: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        self._skeleton_bones_cache: Dict[Tuple[int, ...], int] = {}
        self._mask_cache: Dict[Tuple[object, ...], Tensor] = {}

    def _mask_for_tokens(self, scores: FloatTensor, tokens: Tuple[int, ...]) -> Tensor:
        key = ("tokens", scores.device.type, scores.device.index, scores.dtype, scores.shape[-1], tokens)
        mask = self._mask_cache.get(key)
        if mask is None:
            mask = scores.new_full((scores.shape[-1],), float("-inf"))
            mask[list(tokens)] = 0
            self._mask_cache[key] = mask
        return mask

    def _skin_mask(self, scores: FloatTensor) -> Tensor:
        key = ("skin", scores.device.type, scores.device.index, scores.dtype, scores.shape[-1])
        mask = self._mask_cache.get(key)
        if mask is None:
            mask = scores.new_full((scores.shape[-1],), float("-inf"))
            mask[self.tokenizer.vocab_size:self.eos_token_id] = 0
            self._mask_cache[key] = mask
        return mask

    def _final_eos_mask(self, scores: FloatTensor) -> Tensor:
        key = ("final_eos", scores.device.type, scores.device.index, scores.dtype, scores.shape[-1])
        mask = self._mask_cache.get(key)
        if mask is None:
            mask = scores.new_full((scores.shape[-1],), float("-inf"))
            mask[self.eos_token_id] = 0
            self._mask_cache[key] = mask
        return mask

    def __call__(self, input_ids: Tensor, scores: FloatTensor) -> FloatTensor:
        # HuggingFace calls logits processors once per generated token.  Keep the
        # unavoidable CPU-side tokenizer logic to one device sync per call and
        # cache grammar/skin masks so beams do not repeatedly rescan prefixes.
        input_ids_cpu = input_ids.detach().cpu().numpy()
        masks = []
        for sequence in input_ids_cpu:
            sequence = np.concatenate((self.init_ids, sequence.astype(np.int64, copy=False)))
            switch_positions = np.flatnonzero(sequence == self.switch_token_id)
            if switch_positions.size > 0:
                where = int(switch_positions[0])
                skeleton_key = tuple(int(x) for x in sequence[:where + 1])
                J = self._skeleton_bones_cache.get(skeleton_key)
                if J is None:
                    J = self.tokenizer.bones_in_sequence(ids=sequence)
                    self._skeleton_bones_cache[skeleton_key] = J
                skin_token_count = len(sequence) - where - 1
                expected_skin_tokens = J * self.tokens_per_skin
                masks.append(
                    self._final_eos_mask(scores)
                    if skin_token_count >= expected_skin_tokens
                    else self._skin_mask(scores)
                )
            else:
                prefix_key = tuple(int(x) for x in sequence)
                tokens = self._allowed_tokens_cache.get(prefix_key)
                if tokens is None:
                    tokens = tuple(self.tokenizer.next_posible_token(ids=sequence))
                    self._allowed_tokens_cache[prefix_key] = tokens
                masks.append(self._mask_for_tokens(scores, tokens))
        return scores + torch.stack(masks, dim=0)


class SamplingProgressCriteria(StoppingCriteria):
    """Emit lightweight progress updates during autoregressive sampling.

    This is intentionally approximate: we linearly map generated-token count to
    the reserved sampling progress window using a fixed token budget.
    """

    def __init__(
        self,
        progress_callback: Callable[[int, str], None] | None,
        tokenizer: Tokenizer | None = None,
        final_eos_token_id: int | None = None,
        tokens_per_skin: int | None = None,
        start_tokens: Tensor | List[int] | None = None,
        stage: str = "model sampling",
        progress_start: int = 10,
        progress_end: int = 74,
        estimated_total_tokens: int = 240,
        grammar=None,
    ) -> None:
        self.progress_callback = progress_callback
        # A GpuGrammarLogitsProcessor already tracks the switch position and bone
        # count on the device; read them asynchronously instead of copying the
        # sequence to the host (a device sync).
        self.grammar = grammar
        self._snapshot = None
        if grammar is not None:
            from .grammar import AsyncSnapshot
            self._snapshot = AsyncSnapshot()
        self._not_done = None
        self.tokenizer = tokenizer
        self.final_eos_token_id = final_eos_token_id
        self.tokens_per_skin = tokens_per_skin
        if isinstance(start_tokens, Tensor):
            start_tokens = start_tokens.detach().cpu().numpy().tolist()
        self.start_tokens = list(start_tokens) if start_tokens is not None else []
        self.stage = stage
        self.progress_start = progress_start
        self.estimated_total_tokens = max(1, estimated_total_tokens)
        self._max_sampling_progress = max(progress_start, progress_end - 1)
        self._last_percent = progress_start
        # Refreshing the token-count estimate copies the whole growing sequence
        # to CPU (O(n) per step -> O(n^2) over a full generation), so refresh it
        # only periodically. token_count itself needs no device sync.
        self._estimate_interval = 16
        self._cached_estimate = estimated_total_tokens
        self._last_estimate_token_count = -self._estimate_interval

    def _estimated_generated_total(self, generated_ids: Tensor) -> int:
        if (
            self.tokenizer is None
            or self.tokens_per_skin is None
            or self.final_eos_token_id is None
        ):
            return self.estimated_total_tokens

        generated = generated_ids.detach().cpu().numpy().astype(np.int64).tolist()
        sequence = self.start_tokens + generated
        try:
            switch_pos = sequence.index(self.tokenizer.eos)
        except ValueError:
            return self.estimated_total_tokens

        try:
            joint_count = self.tokenizer.bones_in_sequence(ids=np.asarray(sequence))
        except Exception:
            return self.estimated_total_tokens

        expected_total_sequence_tokens = switch_pos + 1 + joint_count * self.tokens_per_skin + 1
        return max(1, expected_total_sequence_tokens - len(self.start_tokens))

    def _percent_for_tokens(self, token_count: int) -> int:
        if token_count <= 0:
            return self.progress_start
        span = self._max_sampling_progress - self.progress_start
        if span <= 0:
            return self._max_sampling_progress
        ratio = min(token_count / self.estimated_total_tokens, 1.0)
        return min(
            self._max_sampling_progress,
            self.progress_start + math.floor(span * ratio),
        )

    def _estimate_from_grammar(self) -> int:
        value = self._snapshot.poll()
        if value is None or not value[0]:
            return self.estimated_total_tokens
        _, switch_len, bones = value
        return max(1, int(switch_len) + int(bones) * self.tokens_per_skin + 1)

    def __call__(self, input_ids: Tensor, scores: FloatTensor, **kwargs) -> torch.BoolTensor:
        if self.progress_callback is not None:
            generated_ids = input_ids[0]
            token_count = int(generated_ids.shape[0])
            if token_count - self._last_estimate_token_count >= self._estimate_interval:
                if self._snapshot is not None:
                    state = self.grammar.progress_state()
                    if state is not None:
                        self._snapshot.request(state)
                    self._cached_estimate = self._estimate_from_grammar()
                else:
                    self._cached_estimate = self._estimated_generated_total(generated_ids)
                self._last_estimate_token_count = token_count
            elif self._snapshot is not None:
                self._cached_estimate = self._estimate_from_grammar()
            self.estimated_total_tokens = max(token_count, self._cached_estimate)
            percent = self._percent_for_tokens(token_count)
            if percent > self._last_percent:
                self._last_percent = percent
                self.progress_callback(percent, f"{self.stage} ({token_count} tokens)")
        # Never stops a row; one cached tensor instead of an allocation per step.
        not_done = self._not_done
        if not_done is None or not_done.shape[0] != input_ids.shape[0] or not_done.device != input_ids.device:
            not_done = self._not_done = torch.zeros((input_ids.shape[0],), dtype=torch.bool,
                                                    device=input_ids.device)
        return not_done

class TokenRig(ModelSpec):

    def __init__(self, model_config, transform_config, tokenizer_config=None, *, skeleton_vocab_size=None):
        assert tokenizer_config is not None
        super().__init__(model_config=model_config, transform_config=transform_config, tokenizer_config=tokenizer_config)
        
        cfg = self.model_config
        
        self.tokens_per_skin: int = cfg['tokens_per_skin']
        self.tokens_skin_cond: int = cfg['tokens_skin_cond']

        self.use_rope: bool = cfg.get('use_rope', True)
        self.encode_repeat: int = cfg.get('encode_repeat', 4)
        
        self.skin_warmup_start_epoch: int = cfg.get('skin_warmup_start_epoch', 0)
        self.skin_warmup_end_epoch: int = cfg.get('skin_warmup_end_epoch', -1)

        self.vae = None
        if skeleton_vocab_size is None:
            pretrained_vae = str(resolve_model_path(cfg['pretrained_vae']))
            self.model_config['pretrained_vae'] = pretrained_vae
            self.vae = SkinVAEModel.load_from_system_checkpoint(pretrained_vae).to(torch.bfloat16)
            for param in self.vae.parameters():
                param.requires_grad_(False)
            self.vae.eval()

        self.mesh_encoder = get_mesh_encoder(**cfg['mesh_encoder'])
        
        assert (
            isinstance(self.mesh_encoder, MAP_MESH_ENCODER.michelangelo) or
            isinstance(self.mesh_encoder, MAP_MESH_ENCODER.michelangelo_encoder)
        )
        self.mesh_encoder = self.mesh_encoder.to(torch.bfloat16)
        
        self.tokenizer: Tokenizer = get_tokenizer(**tokenizer_config)
        # (tokenizer codebook, fsq vae codebook)
        if skeleton_vocab_size is None:
            self.vocab_size = self.tokenizer.vocab_size + self.vae.vocab_size + 1
        else:
            if skeleton_vocab_size <= self.tokenizer.vocab_size + 1:
                raise ValueError("checkpoint has no room for skin codes and final EOS")
            self.vocab_size = skeleton_vocab_size
        self.eos = self.vocab_size - 1
        
        _d = cfg['llm'].copy()
        self.hidden_size = _d['hidden_size']

        _d['vocab_size'] = self.vocab_size
        if LLM_LOCAL_DIR.exists():
            _d['pretrained_model_name_or_path'] = str(LLM_LOCAL_DIR)
        llm_config = AutoConfig.from_pretrained(**_d)
        llm_config.dtype = torch.bfloat16
        llm_config.pre_norm = True
        self.llm_config = llm_config
        # Build directly on the target device in bfloat16 so the ~600M LLM
        # parameters do not require an extra float32 copy during startup.
        llm_init_device = os.environ.get(
            "SKINTOKENS_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
        )
        with torch.device(llm_init_device):
            self.transformer = AutoModelForCausalLM.from_config(
                config=llm_config, attn_implementation=LLM_ATTN_IMPL
            )
        # Decoding is greedy: clear sampling defaults so transformers does not
        # warn that they are set while do_sample=False.
        for flag in ("temperature", "top_k", "top_p"):
            setattr(self.transformer.generation_config, flag, None)
        
        self.output_proj = nn.Sequential(
            nn.Linear(self.mesh_encoder.width, self.hidden_size),
            nn.RMSNorm(self.hidden_size),
        ).to(torch.bfloat16)
        
        init_scale = cfg.get('init_scale', None)
        if init_scale is not None:
            self.initialize_weights(init_scale)
    

    def initialize_weights(self, s: float):
        def init_linear(l, stddev):
            nn.init.normal_(l.weight, std=stddev)
            if l.bias is not None:
                nn.init.constant_(l.bias, 0.0)
        init_scale = s * math.sqrt(1.0 / self.mesh_encoder.width)

        for m in self.mesh_encoder.modules():
            if isinstance(m, nn.Linear):
                init_linear(m, stddev=init_scale)
        init_scale = s * math.sqrt(1.0 / self.hidden_size)
        for m in self.output_proj.modules():
            if isinstance(m, nn.Linear):
                init_linear(m, stddev=init_scale)
    
    def get_skin_warmup_rate(self, steps_per_epoch: int) -> float:
        if self.current_epoch < self.skin_warmup_start_epoch:
            return 0.
        if self.current_epoch > self.skin_warmup_end_epoch:
            return 1.
        start_steps = self.skin_warmup_start_epoch * steps_per_epoch
        end_steps = (self.skin_warmup_end_epoch+1) * steps_per_epoch
        rate = (self.global_step-start_steps) / (end_steps-start_steps)
        return min(max((1.0-math.cos(math.pi * rate))/2, 0), 1)

    @torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    def training_step(self, batch: Dict) -> Dict:
        raise NotImplementedError()
    
    def make_start_tokens(self, **kwargs) -> List[List[int]]:
        skeleton_tokens = kwargs.get('skeleton_tokens', None)
        skeleton_mask = kwargs.get('skeleton_mask', None)
        num_joints = kwargs.get('num_joints', None)
        parents = kwargs.get('parents', None)
        cls = kwargs.get('cls', None)
        start_tokens_list = []
        
        batch_size = 1
        if skeleton_tokens is not None:
            batch_size = len(skeleton_tokens)
        elif cls is not None:
            batch_size = len(cls)
        elif num_joints is not None:
            batch_size = len(num_joints)
        elif parents is not None:
            batch_size = len(parents)
        else:
            assert 0, "must provide one of skeleton_tokens, cls, num_joints, parents"
        for i in range(batch_size):
            if skeleton_tokens is not None:
                _skeleton_tokens = skeleton_tokens[i]
                _skeleton_mask = skeleton_mask[i] if skeleton_mask is not None else None
                assert _skeleton_tokens[0] == self.tokenizer.bos
                if skeleton_mask is not None:
                    start_tokens = _skeleton_tokens[_skeleton_mask==1]
                else:
                    start_tokens = _skeleton_tokens
            else:
                start_tokens = [self.tokenizer.bos]
                start_tokens += self.tokenizer.make_cls_head(
                    cls=cls[i] if cls is not None else None,
                    num_joints=num_joints[i] if num_joints is not None else None,
                    parents=parents[i] if parents is not None else None,
                )
            if isinstance(start_tokens, Tensor):
                start_tokens = start_tokens.detach().cpu().numpy().tolist()
            start_tokens_list.append(start_tokens)
        return start_tokens_list
    
    @torch.inference_mode()
    @torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    def generate(
        self,
        vertices: Tensor,
        normals: Tensor,
        cls: str|None=None,
        skeleton_tokens: np.ndarray|Tensor|None=None,
        only_ids: bool=False,
        return_decode_dict: bool=False,
        num_joints: int|None=None,
        parents: Tensor|None=None,
        progress_callback=None,
        skeleton_only: bool=False,
        **kwargs,
    ) -> List[TokenRigResult]:
        """Greedily decode one rig per point cloud, all clouds in one batch.

        ``vertices``/``normals`` are ``(S, N, 3)`` (S point clouds sampled from
        the same mesh) or ``(N, 3)`` for a single one; returns S results.
        Decoding is fixed to greedy single-beam search, so a result depends only
        on its point cloud (and the batch size S, through kernel selection).
        """
        if not skeleton_only and (self.vae is None or not isinstance(self.vae.model, SkinFSQCVAEModel)):
            raise ValueError("full generation requires a skin VAE")
        if skeleton_only and skeleton_tokens is not None:
            raise ValueError("skeleton_only expects a mesh without a supplied skeleton")
        fixed = FIXED_DECODING_KWARGS & kwargs.keys()
        if fixed:
            raise TypeError(f"decoding is fixed to greedy search; do not pass {sorted(fixed)}")
        if vertices.dim() == 2:
            vertices, normals = vertices.unsqueeze(0), normals.unsqueeze(0)
        assert vertices.dim() == 3 and normals.shape == vertices.shape, 'expected (S, N, 3) point clouds'
        num_samples = vertices.shape[0]

        cond, cond_latents, learned_mesh_cond = self.encode_condition(vertices, normals, skeleton_only)
        device = cond.device
        start_tokens = torch.tensor(
            [self.prompt_tokens(cls=cls, skeleton_tokens=skeleton_tokens,
                                num_joints=num_joints, parents=parents)],
            device=device)  # (1, seq_len)
        if num_samples > 1:
            start_tokens = start_tokens.repeat(num_samples, 1)  # (num_samples, seq_len)

        start_embed = self.transformer.get_input_embeddings()(start_tokens)
        inputs_embeds = torch.cat([learned_mesh_cond, start_embed], dim=1)
        
        # Note: progress callback during token generation is not supported
        # in transformers >=4.41 (CallbackHandler was removed). Use a custom
        # stopping criterion instead, which is called once per decode step.
        gen_kwargs = dict(kwargs)
        logits_processor = get_logits_processor(
            tokenizer=self.tokenizer,
            eos=self.eos,
            tokens_per_skin=self.tokens_per_skin,
            start_tokens=start_tokens[0],
        )
        from .grammar import GpuGrammarLogitsProcessor
        grammar = logits_processor[0] if isinstance(logits_processor[0], GpuGrammarLogitsProcessor) else None
        if progress_callback is not None:
            max_new_tokens = int(gen_kwargs.get("max_new_tokens") or 240)
            estimated_total_tokens = max(240, min(max_new_tokens, 512))
            gen_kwargs.setdefault('stopping_criteria', StoppingCriteriaList()).append(
                SamplingProgressCriteria(
                    progress_callback=progress_callback,
                    tokenizer=self.tokenizer,
                    final_eos_token_id=self.eos,
                    tokens_per_skin=None if skeleton_only else self.tokens_per_skin,
                    start_tokens=start_tokens[0],
                    estimated_total_tokens=estimated_total_tokens,
                    grammar=None if skeleton_only else grammar,
                )
            )

        results = self.transformer.generate(
            inputs_embeds=inputs_embeds,
            bos_token_id=self.tokenizer.bos,
            # tokenizer.eos ends the skeleton; skin codes follow until self.eos.
            eos_token_id=self.tokenizer.eos if skeleton_only else self.eos,
            pad_token_id=self.tokenizer.pad,
            logits_processor=logits_processor,
            # Greedy: the grammar masks the logits, then the argmax is taken.
            do_sample=False,
            num_beams=1,
            **gen_kwargs,
        )
        if progress_callback is not None:
            progress_callback(74, f"preparing for export...")

        return [
            self.result_from_ids(start_tokens[i], results[i], cond[i], None if skeleton_only else cond_latents[i],
                                 skeleton_only=skeleton_only,
                                 only_ids=only_ids, return_decode_dict=return_decode_dict,
                                 progress_callback=progress_callback)
            for i in range(num_samples)
        ]

    # The pieces of :meth:`generate`, also used by the continuous-batching
    # decoder (src/model/batch_decode.py), which runs the token loop itself.

    def encode_condition(self, vertices: Tensor, normals: Tensor, skeleton_only=False) -> Tuple[Tensor, Tensor|None, Tensor]:
        """``(S, N, 3)`` point clouds → ``(cond, cond_latents, mesh_cond)``: the
        skin VAE's condition and latents, and the LLM's mesh-condition embeddings
        ``(S, L, hidden)``. Run under bf16 autocast, as :meth:`generate` does."""
        cond = torch.cat([vertices, normals], dim=-1)  # (S, N, 6)
        if skeleton_only:
            return cond, None, encode_mesh_cond(
                self.mesh_encoder, self.output_proj, self.tokens_skin_cond,
                {'vertices': vertices, 'normals': normals})
        # A fixed seed for the VAE's own point subsample: the clouds are already
        # randomly sampled (and shuffled), so this only removes a second,
        # unseeded source of run-to-run variation.
        _, cond_latents = self.vae.model._encode(
            x=None,
            cond=cond,
            num_tokens=self.tokens_per_skin,
            cond_tokens=self.tokens_skin_cond,
            return_z=False,
            seed=0,
        )
        assert cond_latents is not None
        learned_mesh_cond = encode_mesh_cond(self.mesh_encoder, self.output_proj, self.tokens_skin_cond, {'vertices': vertices, 'normals': normals})
        return cond, cond_latents, learned_mesh_cond

    def prompt_tokens(self, cls: str|None=None, skeleton_tokens=None, num_joints=None,
                      parents=None) -> List[int]:
        """The token prompt one point cloud is decoded from (``[bos, cls]`` for a plain mesh)."""
        if isinstance(skeleton_tokens, np.ndarray):
            skeleton_tokens = torch.from_numpy(skeleton_tokens).to(self.device)
        return self.make_start_tokens(
            cls=None if cls is None else [cls],
            skeleton_tokens=None if skeleton_tokens is None else [skeleton_tokens],
            num_joints=None if num_joints is None else [num_joints],
            parents=None if parents is None else [parents],
        )[0]

    @torch.inference_mode()
    @torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    def prepare_prompts(self, vertices: Tensor, normals: Tensor, cls: str|None=None, skeleton_only=False) -> List[Dict]:
        """One decoding prompt per ``(S, N, 3)`` point cloud of a plain mesh:
        ``inputs_embeds`` ``(L, hidden)`` (mesh condition, then ``[bos, cls]``),
        ``start_tokens``, and the ``cond``/``cond_latents`` its skin decodes from."""
        if vertices.dim() == 2:
            vertices, normals = vertices.unsqueeze(0), normals.unsqueeze(0)
        cond, cond_latents, mesh_cond = self.encode_condition(vertices, normals, skeleton_only)
        start_tokens = self.prompt_tokens(cls=cls)
        start_embed = self.transformer.get_input_embeddings()(
            torch.tensor([start_tokens], device=cond.device))
        return [
            {"inputs_embeds": torch.cat([mesh_cond[i:i + 1], start_embed], dim=1)[0],
             "start_tokens": start_tokens, "cond": cond[i], "cond_latents": None if skeleton_only else cond_latents[i]}
            for i in range(cond.shape[0])
        ]

    @torch.inference_mode()
    @torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    def result_from_ids(self, start_tokens: Tensor|List[int], generated_ids: Tensor,
                        cond: Tensor, cond_latents: Tensor|None, only_ids: bool=False,
                        return_decode_dict: bool=False, progress_callback=None, skeleton_only=False) -> TokenRigResult:
        """One sample's result from its generated tokens (the prompt not included):
        the skeleton detokenized and, unless asked not to, its skin decoded."""
        if not isinstance(start_tokens, Tensor):
            start_tokens = torch.tensor(start_tokens, device=generated_ids.device)
        output_ids = torch.cat([start_tokens.to(generated_ids.device, generated_ids.dtype),
                                generated_ids])
        res = TokenRigResult()
        res.input_ids = start_tokens
        res.output_ids = output_ids
        if only_ids:
            return res
        res.cond = cond
        res.cond_latents = cond_latents
        if return_decode_dict:
            return res
        if skeleton_only:
            res.detokenize_output = self.detokenize_skeleton(output_ids.detach().cpu().numpy())
            return res
        d = decode(
            cond=cond,
            cond_latents=cond_latents,
            inputs_ids=output_ids,
            tokenizer=self.tokenizer,
            tokens_per_skin=self.tokens_per_skin,
            vae=self.vae,
            encode_repeat=DECODE_JOINT_BATCH,
            progress_callback=progress_callback,
        )
        res.skin_pred = d['skin_pred']
        res.detokenize_output = d['detokenize_output']
        return res

    def detokenize_skeleton(self, ids: np.ndarray) -> DetokenizeOutput:
        """Decode one row independently, ignoring padding after skeleton EOS."""
        ends = np.flatnonzero(ids == self.tokenizer.eos)
        if not len(ends):
            raise GenerationError("generation ended before the skeleton was complete")
        return self.tokenizer.detokenize(ids=ids[:ends[0] + 1])

    def attach_asset(self, res: TokenRigResult, asset: Asset, sampled_vertices: np.ndarray,
                     interpolate_skin: bool=True, skeleton_only=False) -> TokenRigResult:
        """Set ``res.asset``: *asset*'s mesh with the predicted skeleton and its
        skin, interpolated onto the mesh vertices or, with
        ``interpolate_skin=False``, left at *sampled_vertices*. Raises
        :class:`GenerationError` for a rig that cannot be decoded."""
        if res.detokenize_output is None:
            raise GenerationError("generation produced an undecodable skeleton")
        if res.skin_pred is None and not skeleton_only:
            where_eos = (
                torch.where(res.output_ids == self.tokenizer.eos)[0]
                if res.output_ids is not None else torch.empty(0)
            )
            actual = 0
            if res.output_ids is not None and where_eos.numel() > 0:
                actual = max(0, res.output_ids.shape[0] - where_eos[0].item() - 1)
            expected = res.detokenize_output.joints.shape[0] * self.tokens_per_skin
            raise GenerationError(
                "generation produced incomplete skin tokens: "
                f"expected {expected}, got {actual}"
            )
        interpolate_skin = interpolate_skin and not skeleton_only
        sampled_skin = None if skeleton_only else res.skin_pred.detach().float().cpu().numpy()
        res.asset = Asset.from_data(
            vertices=asset.vertices.copy(),
            faces=asset.faces.copy() if asset.faces is not None else None,
            sampled_vertices=sampled_vertices if interpolate_skin else None,
            sampled_skin=sampled_skin if interpolate_skin else None,
            joints=res.detokenize_output.joints,
            parents=np.array(res.detokenize_output.parents),
            joint_names=res.detokenize_output.joint_names,
            cls=asset.cls,
            path=asset.path,
        )
        if not interpolate_skin and not skeleton_only:
            res.asset.sampled_vertices = sampled_vertices
            res.asset.sampled_vertex_groups = {'skin': sampled_skin}
        return res

    def _debug_export(
        self,
        batch: Dict,
        cond: Tensor,
        cond_latents: Tensor,
        inputs_ids: Tensor,
        id: int=0,
        path: str='res.glb',
    ):
        if inputs_ids.dim() == 2:
            assert cond_latents.dim() == cond.dim() == 3, f"Expected 3 dimensions, got {cond_latents.dim()}, {cond.dim()}"
            cond = cond[id]
            cond_latents = cond_latents[id]
            inputs_ids = inputs_ids[id]
        res = decode(
            cond=cond,
            cond_latents=cond_latents,
            inputs_ids=inputs_ids,
            tokenizer=self.tokenizer,
            tokens_per_skin=self.tokens_per_skin,
            vae=self.vae,
        )
        detokenize_output: DetokenizeOutput = res['detokenize_output']
        origin_asset: Asset = batch['model_input'][id].asset
        asset = Asset.from_data(
            vertices=origin_asset.vertices,
            faces=origin_asset.faces,
            sampled_vertices=batch['vertices'][id].detach().cpu().numpy(),
            sampled_skin=res['skin_pred'].detach().cpu().numpy(),
            parents=np.array(detokenize_output.parents),
            joint_names=detokenize_output.joint_names,
            joints=detokenize_output.joints,
        )
        from ..rig_package.parser.glb import GlbParser
        GlbParser.export_asset(asset, filepath=path)
    
    def process_fn(self, batch: List[ModelInput]) -> List[Dict]:
        res = []
        max_length = 0
        for b in batch:
            if b.tokens is not None:
                max_length = max(max_length, b.tokens.shape[0])
        res = []
        for b in batch:
            if b.tokens is not None:
                skeleton_tokens = np.pad(b.tokens, ((0, max_length-b.tokens.shape[0])), 'constant', constant_values=self.tokenizer.pad)
                skeleton_mask = np.pad(np.ones_like(b.tokens), ((0, max_length-b.tokens.shape[0])), 'constant', constant_values=0)
            else:
                skeleton_tokens = None
                skeleton_mask = None
            _d = {
                'vertices': torch.from_numpy(b.asset.sampled_vertices).float(),
                'normals': torch.from_numpy(b.asset.sampled_normals).float(),
                'non': {
                    'cls': b.asset.cls,
                }
            }
            if skeleton_mask is not None:
                _d.update({
                    'skeleton_tokens': skeleton_tokens,
                    'skeleton_mask': skeleton_mask,
                })
                _d['non'].update({
                    'parents': b.asset.parents,
                    'num_bones': b.asset.J,
                })
            if b.asset.sampled_vertex_groups is not None and 'skin' in b.asset.sampled_vertex_groups:
                assert b.asset.meta is not None
                _d['non'].update({
                    'cls': b.asset.cls,
                    'uniform_skin': torch.from_numpy(b.asset.sampled_vertex_groups['skin']).float(),
                    'skin_samples': b.asset.skin_samples,
                    'dense_indices': b.asset.meta['dense_indices'],
                    'dense_skin': torch.from_numpy(b.asset.meta['dense_skin']).float(),
                    'dense_vertices': torch.from_numpy(b.asset.meta['dense_vertices']).float(),
                    'dense_normals': torch.from_numpy(b.asset.meta['dense_normals']).float(),
                })
            res.append(_d)
        return res
    
    @torch.inference_mode()
    def predict_step(
        self,
        batch: Dict,
        no_cls: bool=False,
        skeleton_tokens=None,
        parents=None,
        num_joints=None,
        make_asset: bool=False,
        progress_callback=None,
        interpolate_skin: bool=True,
        skeleton_only: bool=False,
        **kwargs
    ) -> Dict:
        """``batch['vertices']``/``['normals']`` are ``(B, P, 3)`` (one point
        cloud per item) or ``(B, S, P, 3)`` (S clouds per item, one result
        each, see :func:`src.data.seeding.sample_point_clouds`).

        With ``skeleton_only=True``, generation stops at the skeleton EOS,
        and the optional asset has no skin.

        With ``make_asset``, each result's ``asset`` is the input mesh with the
        predicted skeleton and its skin interpolated onto the mesh vertices; or,
        with ``interpolate_skin=False``, the skin left at the sampled points
        (``asset.sampled_vertices`` and ``asset.sampled_vertex_groups['skin']``)
        for the caller to interpolate, e.g. only as far as it needs."""
        vertices: Tensor   = batch['vertices']
        normals : Tensor   = batch['normals']
        cls = batch['cls']
        generate_kwargs = deepcopy(batch['generate_kwargs'])

        if vertices.dim() == 2:
            vertices = vertices.unsqueeze(0)
            normals  = normals.unsqueeze(0)
        if vertices.dim() == 3:
            vertices = vertices.unsqueeze(1)
            normals  = normals.unsqueeze(1)
        results = []
        if skeleton_tokens is None:
            skeleton_tokens = [None] * vertices.shape[0]
        d = {}
        for i in range(vertices.shape[0]):
            gen_results = self.generate(
                vertices=vertices[i],
                normals=normals[i],
                skeleton_tokens=skeleton_tokens[i],
                cls=None if no_cls else cls[i],
                parents=None if parents is None else parents[i],
                num_joints=None if num_joints is None else num_joints[i],
                progress_callback=progress_callback,
                skeleton_only=skeleton_only,
                **generate_kwargs,
            )
            for s, res in enumerate(gen_results):
                if make_asset:
                    assert 'model_input' in batch, "need model_input to make asset (in validate/predict mode)"
                    self.attach_asset(res, batch['model_input'][i].asset,
                                      vertices[i, s].detach().float().cpu().numpy(),
                                      interpolate_skin=interpolate_skin, skeleton_only=skeleton_only)
                results.append(res)
        d['results'] = results
        return d
    
    def forward(self, batch: Dict) -> Dict[str, Tensor]:
        return self.training_step(batch=batch)

def _check(x: Tensor, s, m=None):
    assert isinstance(s, (list, tuple)), "Expected shape must be a list or tuple"
    assert x.dim() == len(s), f"Expected {len(s)} dims, got {x.dim()}"
    for i, (dim_actual, dim_expected) in enumerate(zip(x.shape, s)):
        if dim_expected is not None and dim_expected != -1:
            if m is None:
                assert dim_actual == dim_expected, f"Shape mismatch at dim {i}: expected {dim_expected}, got {dim_actual}"
            else:
                assert dim_actual == dim_expected, f"Shape mismatch at dim {i}: expected {dim_expected}, got {dim_actual}. Message: {m}"

def encode_mesh_cond(mesh_encoder, output_proj, tokens_skin_cond, batch: Dict) -> Tensor:
    vertices = batch['vertices'] # (B, N, 3)
    normals = batch['normals'] # (B, N, 3)
    assert isinstance(vertices, Tensor)
    assert isinstance(normals, Tensor)
    if (len(vertices.shape) == 3):
        shape_embed, latents, token_num, pre_pc = mesh_encoder.encode_latents(pc=vertices, feats=normals) # type: ignore
    else:
        shape_embed, latents, token_num, pre_pc = mesh_encoder.encode_latents(pc=vertices.unsqueeze(0), feats=normals.unsqueeze(0)) # type: ignore
    latents = output_proj(latents)
    return latents

@torch.no_grad()
def encode(
    tokenizer: Tokenizer,
    vae: SkinVAEModel,
    vae_input: VaeInput,
    encode_repeat: int,
    tokens_skin_cond: int,
    tokens_per_skin: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Returns:
        skin_tokens: (B, tokens_per_skin*J)
        
        cond_latents: (B, tokens_skin_cond, vae.latent_channels)
        
        skin_mask: (B, tokens_per_skin*J), 1 -> skin, 0 -> pad
    """
    device = vae_input.uniform_cond.device
    B = vae_input.B
    J = vae_input.max_J
    _, cond_latents, codes, _ = vae.encode(vae_input=vae_input, num_tokens=tokens_per_skin, full=True, encode_repeat=encode_repeat)
    codes = codes[:, :tokens_per_skin]
    indices = vae_input.get_flatten_indices()
    
    skin_tokens = torch.full((B, J * tokens_per_skin), tokenizer.pad, dtype=torch.long, device=device)
    skin_mask = torch.zeros_like(skin_tokens, dtype=torch.long)
    j_counters = [0 for _ in range(B)]
    for idx, batch_id in enumerate(indices):
        j = j_counters[batch_id]
        s = j * tokens_per_skin
        t = s + tokens_per_skin
        skin_tokens[batch_id, s:t] = codes[idx] + tokenizer.vocab_size
        skin_mask[batch_id, s:t] = 1
        j_counters[batch_id] += 1
    
    assert cond_latents is not None
    _check(cond_latents, (B, tokens_skin_cond, vae.latent_channels))
    _check(skin_tokens, (B, J * tokens_per_skin))
    _check(skin_mask, (B, J * tokens_per_skin))
    return skin_tokens, cond_latents, skin_mask

def prepare_llm_tokens(
    tokenizer: Tokenizer,
    eos: int,
    skeleton_tokens: Tensor,
    skeleton_mask: Tensor,
    skin_tokens: Tensor,
    skin_mask: Tensor,
    cond_latents: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Args:
        skeleton_tokens: (B, n)
        
        skeleton_mask: (B, n)
        
        skin_tokens: (B, tokens_per_skin*J)
        
        skin_mask: (B, tokens_per_skin*J)
        
        cond_latents: (B, tokens_skin_cond, vae.latent_channels)

    Returns:
        llm_tokens: (B, seq_len)
        
        attention_mask: (B, seq_len), 1 -> attend, 0 -> pad
    """
    B = skeleton_tokens.shape[0]
    inputs_ids = torch.ones((B, skeleton_tokens.shape[1] + skin_tokens.shape[1] + 1), dtype=torch.long, device=skeleton_tokens.device) * tokenizer.pad
    num_skeleton = skeleton_mask.sum(dim=1)
    num_skin = skin_mask.sum(dim=1)
    attention_mask = torch.ones((B, inputs_ids.shape[1]), dtype=torch.float32, device=skeleton_tokens.device)
    llm_skeleton_mask = torch.ones_like(attention_mask, dtype=torch.bool)
    llm_skin_mask = torch.ones_like(attention_mask, dtype=torch.bool)
    for i in range(B):
        length = num_skeleton[i] + num_skin[i]
        inputs_ids[i, :num_skeleton[i]] = skeleton_tokens[i, :num_skeleton[i]]
        inputs_ids[i, num_skeleton[i]:num_skeleton[i]+num_skin[i]] = skin_tokens[i, :num_skin[i]]
        inputs_ids[i, num_skeleton[i]+num_skin[i]] = eos   # add an eos
        attention_mask[i, length+1:] = 0.
        llm_skeleton_mask[i, num_skeleton[i]:] = 0
        llm_skin_mask[i, :num_skeleton[i]] = 0
        llm_skin_mask[i, length+1:] = 0
    
    seq_len = inputs_ids.shape[1]
    _check(inputs_ids, (B, seq_len))
    _check(attention_mask, (B, seq_len))
    return inputs_ids, attention_mask, llm_skeleton_mask, llm_skin_mask

def get_logits_processor(tokenizer: Tokenizer, eos: int, tokens_per_skin: int, start_tokens):
    # The GPU state machine needs no device sync per token; the host version
    # remains for other tokenizers and as a switch-off (SKINTOKENS_GPU_GRAMMAR=0).
    from . import grammar
    processor_cls = (grammar.GpuGrammarLogitsProcessor
                     if grammar.gpu_grammar_enabled() and grammar.supports(tokenizer)
                     else VocabSwitchingLogitsProcessor)
    processor = processor_cls(
        tokenizer=tokenizer,
        switch_token_id=tokenizer.eos,
        eos_token_id=eos,
        tokens_per_skin=tokens_per_skin,
        init=start_tokens,
    )
    return LogitsProcessorList([processor])

@torch.no_grad()
def decode(
    cond: Tensor,
    cond_latents: Tensor,
    inputs_ids: Tensor,
    tokenizer: Tokenizer,
    tokens_per_skin: int,
    vae: SkinVAEModel,
    encode_repeat: int=1,
    progress_callback: Callable[[int, str], None] | None = None,
    decode_progress_start: int = 74,
    decode_progress_end: int = 84,
) -> Dict:
    """
    inputs_ids: (seq_len)

    cond: (N, c)

    cond_latents: (tokens_skin_cond, dim)
    """
    assert cond.dim() == 2, 'do not support batch'
    assert cond_latents.dim() == 2, 'do not support batch'
    
    where_eos = torch.where(inputs_ids == tokenizer.eos)
    if where_eos[0].shape[0] == 0:
        raise GenerationError("generation ended before the skeleton was complete")
    where_eos = where_eos[0][:1]
    skeleton_tokens = inputs_ids[:where_eos+1]
    skeleton_tokens = np.array(skeleton_tokens.detach().cpu().numpy())
    detokenize_output = tokenizer.detokenize(ids=skeleton_tokens)
    J = detokenize_output.joints.shape[0]
    
    skin_tokens = inputs_ids[where_eos+1:where_eos+1+J*tokens_per_skin]
    if skin_tokens.shape != (J*(tokens_per_skin),):
        return {
            'skin_pred': None,
            'detokenize_output': detokenize_output,
        }
    model = vae.model
    N = cond.shape[0]
    # The point head's queries depend only on the points, not on the joint:
    # embedded once and shared by every joint (broadcast, not copied).
    queries = None
    cond_latents = cond_latents.unsqueeze(0)
    skin = torch.empty((N, J), dtype=torch.float32, device=cond.device)
    b_max = max(1, encode_repeat)
    # Points per head call: the head's activations (~16 KiB a row, rows =
    # joints x points) dominate decode memory, so they are bounded by rows.
    point_chunk = max(1, DECODE_POINT_ROWS // b_max)
    progress_span = max(1, decode_progress_end - decode_progress_start)
    total_steps = max(1, (J + b_max - 1) // b_max)
    for step_idx, j0 in enumerate(range(0, J, b_max)):
        j1 = min(j0 + b_max, J)
        b = j1 - j0
        indices = skin_tokens[j0 * tokens_per_skin:j1 * tokens_per_skin].unsqueeze(0) - tokenizer.vocab_size
        z = model.FSQ.indices_to_codes(indices).reshape(b, tokens_per_skin, -1)
        if vae.sample_tokens != vae.compress_tokens:
            z = vae.up_perceiver(z)
        kv = model.decode_latents(z, cond_latents.expand(b, -1, -1))
        if queries is None:
            queries = model.embed_points(cond.unsqueeze(0), kv.dtype)
        for p0 in range(0, N, point_chunk):
            p1 = min(p0 + point_chunk, N)
            logits = model.decode_points(kv, queries[:, p0:p1].expand(b, -1, -1))  # (b, n, 1)
            skin[p0:p1, j0:j1] = logits[..., 0].transpose(0, 1)
            del logits
        del kv, z

        if progress_callback is not None:
            pct = decode_progress_start + (progress_span * (step_idx + 1)) // total_steps
            progress_callback(min(pct, decode_progress_end), f"decoding joints ({j1}/{J})")

    return {
        'skin_pred': skin,
        'detokenize_output': detokenize_output,
    }

@torch.no_grad()
def decode_multi(
    cond: Tensor,
    cond_latents: Tensor,
    inputs_ids: List[Tensor],
    tokenizer: Tokenizer,
    tokens_per_skin: int,
    vae: SkinVAEModel,
    is_numpy: bool=True,
    encode_repeat: int=1,
) -> List[Dict]:
    """
    inputs_ids: List[(seq_len)]

    cond: (N, c)

    cond_latents: (tokens_skin_cond, dim)
    """
    assert cond.dim() == 2, 'do not support batch'
    assert cond_latents.dim() == 2, 'do not support batch'
    
    B = len(inputs_ids)
    res = [{'skin_pred': None, 'detokenize_output': None} for _ in range(B)]
    device = cond.device
    batch_mapping = []
    skin_tokens_list = []
    oks = []
    oks_J = []
    for i in range(B):
        where_eos = torch.where(inputs_ids[i] == tokenizer.eos)
        if where_eos[0].shape[0] == 0:
            print(f"decode_multi: {i} has bad skeleton")
            continue
        where_eos = where_eos[0][:1]
        skeleton_tokens = inputs_ids[i][:where_eos+1]
        skeleton_tokens = np.array(skeleton_tokens.detach().cpu().numpy())
        try:
            detokenize_output = tokenizer.detokenize(ids=skeleton_tokens)
        except Exception as e:
            print(f"decode_multi: error while decoding skeleton: {str(e)}")
            continue
        J = detokenize_output.joints.shape[0]
        res[i]['detokenize_output'] = detokenize_output # type: ignore
        skin_tokens = inputs_ids[i][where_eos+1:where_eos+1+J*tokens_per_skin]
        if skin_tokens.shape != (J*(tokens_per_skin),):
            print(f"decode_multi: {i} has bad skin")
            continue
        batch_mapping.append(torch.full((J,), i, device=device, dtype=torch.long))
        skin_tokens_list.append(skin_tokens)
        oks.append(i)
        oks_J.append(J)
    if len(batch_mapping) == 0:
        return res
    batch_mapping = torch.cat(batch_mapping, dim=0)
    # (1, sum_J*tokens_per_skin)
    skin_tokens = torch.cat(skin_tokens_list, dim=0).unsqueeze(0)
    cond = cond.unsqueeze(0)
    cond_latents = cond_latents.unsqueeze(0)
    skin_list = []
    g = tokens_per_skin * encode_repeat
    sum_J = batch_mapping.shape[0]
    for s in range(0, sum_J*tokens_per_skin, g):
        t = min(s+g, sum_J*tokens_per_skin)
        # (1, m*tokens_per_skin)
        indices = skin_tokens[:, s:t] - tokenizer.vocab_size
        # expect: (m, tokens_per_skin, dim)
        m = (t-s)//tokens_per_skin
        z = vae.model.FSQ.indices_to_codes(indices).reshape(m, tokens_per_skin, -1)
        # (m, n, 1)
        logits = vae.decode(z=z, sampled_cond=cond.repeat(m, 1, 1), cond_tokens=cond_latents.repeat(m, 1, 1))
        skin_pred = logits.reshape(m, logits.shape[1]).permute(1, 0)
        skin_list.append(skin_pred)
    skin = torch.concat(skin_list, dim=1).float()
    for (i, id) in enumerate(oks):
        skin_pred = skin[:, batch_mapping==id].reshape(-1, oks_J[i])
        res[id]['skin_pred'] = skin_pred.detach().cpu().numpy() if is_numpy else skin_pred
    return res
