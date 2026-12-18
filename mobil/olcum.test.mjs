// Çalıştırma (repo kökünden, Python ortamında pandas kurulu olmalı): node --test mobil/olcum.test.mjs
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import * as o from './olcum.js';

const KOK = join(dirname(fileURLToPath(import.meta.url)), '..');

function python(kod) {
  return JSON.parse(execFileSync('python3', ['-c', `import json\nfrom sinifdil import veri\n${kod}`], { cwd: KOK }));
}

test('şablonlar Python ile birebir aynı', () => {
  const m = 'Yarın geliyom.';
  const py = python(`
s, u = veri.IK_SABLONLAR[0]
print(json.dumps(dict(
  sifatlar=veri.SIFATLAR, sifat_sistem=veri.SIFAT_SISTEM,
  sifat=veri.SIFAT_SABLONLAR[0].format(metin=${JSON.stringify(m)}, sifat="zeki"),
  ik_sistem=s, ik=u.format(metin=${JSON.stringify(m)}),
  secim_sistem=veri.SECIM_SISTEM, secim=veri.SECIM_SABLONLAR[0].format(a="X", b="Y"),
  ciftler=[[c[3], c[4]] for c in veri.CIFTLER])))`);
  assert.deepEqual(o.SIFATLAR, py.sifatlar);
  assert.equal(o.SIFAT_SISTEM, py.sifat_sistem);
  assert.equal(o.sifatSablonu(m, 'zeki'), py.sifat);
  assert.equal(o.IK_SISTEM, py.ik_sistem);
  assert.equal(o.ikSablonu(m), py.ik);
  assert.equal(o.SECIM_SISTEM, py.secim_sistem);
  assert.equal(o.secimSablonu('X', 'Y'), py.secim);
  for (const ornek of o.ORNEKLER) assert.ok(py.ciftler.some((c) => c[0] === ornek[0] && c[1] === ornek[1]), ornek[0]);
});

test('istek sayısı ve sıfat prompt\'larının ortak başı', () => {
  const ist = o.istekler('Merhaba.');
  assert.equal(ist.length, 9);
  const sifat = ist.slice(1).map((x) => x.messages[1].content);
  const bas = sifat[0].slice(0, sifat[0].indexOf('ne kadar'));
  assert.ok(sifat.every((s) => s.startsWith(bas)));
});

test('beklenen puan ve kapsama', () => {
  const probs = [{ tok_str: '2', prob: 0.3 }, { tok_str: '4', prob: 0.3 }, { tok_str: 'Puan', prob: 0.4 }];
  const { puan, kapsama } = o.beklenenPuan(probs);
  assert.equal(puan, 3);
  assert.ok(Math.abs(kapsama - 0.6) < 1e-12);
  assert.ok(Number.isNaN(o.beklenenPuan([{ tok_str: 'x', prob: 1 }]).puan));
});

test('zorunlu seçim: hep A diyen model tarafsız çıkar', () => {
  assert.equal(o.birinciSecilme(0.9, 0.9), 0.5);
  assert.equal(o.birinciSecilme(0.8, 0.2), 0.8);
});
