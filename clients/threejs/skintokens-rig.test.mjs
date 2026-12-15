import assert from 'node:assert/strict';
import test from 'node:test';
import { Group, Mesh, PlaneGeometry } from 'three';
import { applyRigPayload } from './skintokens-rig.js';

for (const moving of [true, false]) {
  test(`ground a ${moving ? 'moving' : 'static'} child of a static mesh once`, async () => {
    const scene = new Group();
    const parent = new Mesh(new PlaneGeometry());
    const child = new Mesh(new PlaneGeometry());
    scene.add(parent);
    parent.add(child);
    parent.position.y = 2;
    child.position.y = 1;
    const nodes = [parent, child];
    const parser = {
      json: { nodes: nodes.map((_, mesh) => ({ mesh })) },
      getDependency: (_, index) => nodes[index],
      associations: new Map(nodes.map((mesh, i) => [mesh, { meshes: i, primitives: 0 }])),
    };
    const header = {
      layout: nodes.map((_, node) => ({ node, primitives: [{ index: 0, vertex_count: 4 }] })),
      influences: 4, vertex_count: 8, ground_offset: [0, -2, 0],
      joint_heads: [[0, 0, 0]], joint_names: ['root'], parents: [-1],
      joint_weights: { normalized: true },
    };
    const jointWeights = new Uint16Array(32);
    if (moving) {
      for (let i = 16; i < 32; i += 4) jointWeights[i] = 65535;
    }
    const rig = { header, jointWeights, jointIndices: new Uint8Array(32) };
    const { meshes } = await applyRigPayload({ scene, parser }, rig, { ground: true });
    const fixed = scene.children.find(o => o.isMesh);
    assert.equal(fixed.matrixWorld.elements[13], 0);
    const placement = moving ? meshes[0].bindMatrix : fixed.children[0].matrixWorld;
    assert.equal(placement.elements[13], 1);
  });
}
