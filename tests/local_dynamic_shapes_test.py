# Copyright 2026 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from functools import partial
import gc

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
import jax.numpy as jnp
from jax._src import api
from jax._src import config
from jax._src import core
from jax._src import test_util as jtu
from jax._src.lax import lax as lax_internal
from jax._src.lax import slicing
import numpy as np

jax.config.parse_flags_with_absl()


# -------------------- 5 target helper patterns --------------------

def ragged_reduce_sum(x, s, e):
  return jnp.sum(x[s:e], axis=0)


def ragged_reduce_sum_ref(x, s, e):
  idx = jnp.arange(x.shape[0], dtype=jnp.int32)[:, None]
  mask = (idx >= s) & (idx < e)
  return jnp.sum(jnp.where(mask, x, 0.0), axis=0)


def ragged_tgmm(x, dy, s, e):
  return x[s:e].T @ dy[s:e]


def ragged_tgmm_ref(x, dy, s, e):
  idx = jnp.arange(x.shape[0], dtype=jnp.int32)[:, None]
  mask = (idx >= s) & (idx < e)
  return jnp.where(mask, x, 0.0).T @ jnp.where(mask, dy, 0.0)


def kv_attn(q, k, v, pos):
  # q: [H, D], k: [H, T, D], v: [H, T, D], pos: i32[]
  ks = k[:, :pos]
  vs = v[:, :pos]
  scores = lax.dot_general(q, ks, (((1,), (2,)), ((0,), (0,))))  # [H, n]
  m = jnp.max(scores, axis=-1, initial=-jnp.inf, keepdims=True)
  w = jnp.exp(scores - m)
  denom = jnp.sum(w, axis=-1, keepdims=True)
  probs = w / jnp.where(denom > 0, denom, 1.0)
  return lax.dot_general(probs, vs, (((1,), (1,)), ((0,), (0,))))  # [H, D]


def kv_attn_ref(q, k, v, pos):
  mask = jnp.arange(k.shape[1], dtype=jnp.int32)[None, :] < pos  # [1, T]
  scores = jnp.einsum('hd,htd->ht', q, k)
  scores = jnp.where(mask, scores, -jnp.inf)
  m = jnp.max(scores, axis=-1, initial=-jnp.inf, keepdims=True)
  m_safe = jnp.where(jnp.isfinite(m), m, 0.0)
  w = jnp.where(mask, jnp.exp(scores - m_safe), 0.0)
  denom = jnp.sum(w, axis=-1, keepdims=True)
  probs = w / jnp.where(denom > 0, denom, 1.0)
  return jnp.einsum('ht,htd->hd', probs, v)


def packed_causal_attn(q, k, v, w_out, starts, ends):
  # q, k, v: [T, D], w_out: [D, O], starts/ends: tuple of scalar tracers
  t_idx = jnp.arange(q.shape[0], dtype=jnp.int32)
  doc_outs = []
  for s, e in zip(starts, ends):
    qd, kd, vd = q[s:e], k[s:e], v[s:e]
    pos = t_idx[s:e]
    mask = pos[:, None] >= pos[None, :]
    scores = jnp.where(mask, qd @ kd.T, -jnp.inf)
    m = jnp.max(scores, axis=-1, initial=-jnp.inf, keepdims=True)
    w = jnp.exp(scores - m)
    probs = w / jnp.sum(w, axis=-1, keepdims=True)
    doc_outs.append(probs @ vd)
  packed = jnp.concatenate(doc_outs, axis=0)  # [sum(n_i), D]
  return jnp.sum(packed @ w_out, axis=0)  # [O]


def packed_causal_attn_ref(q, k, v, w_out, starts, ends):
  total = jnp.zeros((w_out.shape[1],), dtype=q.dtype)
  idx = jnp.arange(q.shape[0], dtype=jnp.int32)
  for s, e in zip(starts, ends):
    in_doc = (idx >= s) & (idx < e)
    mask = in_doc[:, None] & in_doc[None, :] & (idx[:, None] >= idx[None, :])
    scores = jnp.where(mask, q @ k.T, -jnp.inf)
    m = jnp.max(scores, axis=-1, initial=-jnp.inf, keepdims=True)
    m_safe = jnp.where(jnp.isfinite(m), m, 0.0)
    w = jnp.where(mask, jnp.exp(scores - m_safe), 0.0)
    denom = jnp.sum(w, axis=-1, keepdims=True)
    probs = w / jnp.where(denom > 0, denom, 1.0)
    out = jnp.where(in_doc[:, None], probs @ v, 0.0)
    total = total + jnp.sum(out @ w_out, axis=0)
  return total


def ragged_a2a(send_bufs, starts, ends):
  # send_bufs: [R, T, D], starts/ends: nested [R][R] scalar tracers -> [R, D]
  num_ranks = send_bufs.shape[0]
  recv_sums = []
  for dst in range(num_ranks):
    chunks = [send_bufs[src, starts[src][dst]:ends[src][dst]]
              for src in range(num_ranks)]
    recv = jnp.concatenate(chunks, axis=0)  # [sum_src n_{src,dst}, D]
    recv_sums.append(jnp.sum(recv, axis=0))
  return jnp.stack(recv_sums, axis=0)


def ragged_a2a_ref(send_bufs, starts, ends):
  num_ranks, t_len, _ = send_bufs.shape
  idx = jnp.arange(t_len, dtype=jnp.int32)[:, None]
  recv_sums = []
  for dst in range(num_ranks):
    acc = jnp.zeros((send_bufs.shape[2],), dtype=send_bufs.dtype)
    for src in range(num_ranks):
      s, e = starts[src][dst], ends[src][dst]
      mask = (idx >= s) & (idx < e)
      acc = acc + jnp.sum(jnp.where(mask, send_bufs[src], 0.0), axis=0)
    recv_sums.append(acc)
  return jnp.stack(recv_sums, axis=0)


def _eval_closed_jaxpr(closed_jaxpr, *flat_args):
  return core.eval_jaxpr(closed_jaxpr.jaxpr, closed_jaxpr.consts, *flat_args)


def _assert_no_escaped_dshaped(jaxpr: core.Jaxpr):
  for v in (*jaxpr.constvars, *jaxpr.invars, *jaxpr.outvars):
    assert type(v.aval) is not core.DShapedArray, f"escaped DShapedArray: {v.aval}"
  for eqn in jaxpr.eqns:
    if eqn.primitive.name == 'scan':
      sub = eqn.params['jaxpr']
      for v in (*sub.constvars, *sub.invars, *sub.outvars):
        assert type(v.aval) is not core.DShapedArray, (
            f"escaped DShapedArray across scan: {v.aval}")


class LocalDynamicShapesTest(jtu.JaxTestCase):

  def test_flag_gating_off_by_default(self):
    self.assertFalse(jax.config.jax_dynamic_shapes)
    x = jnp.arange(8, dtype=jnp.float32)
    with self.assertRaises(IndexError):
      jax.make_jaxpr(lambda x, s, e: x[s:e].sum())(x, jnp.int32(1), jnp.int32(4))
    with self.assertRaisesRegex(TypeError, 'Shapes must be 1D sequences of concrete'):
      jax.make_jaxpr(lambda n: jnp.broadcast_to(1.0, (n,)))(jnp.int32(3))
    with self.assertRaisesRegex(TypeError, "unhashable type: 'DynamicJaxprTracer'"):
      jax.make_jaxpr(lambda n: lax.broadcast_in_dim(1.0, (n,), ()))(jnp.int32(3))

  def test_dshaped_array_basics(self):
    v1 = core.Var(core.ShapedArray((), np.dtype('int32')))
    v2 = core.Var(core.ShapedArray((), np.dtype('int32')))
    a1 = core.DShapedArray((v1, 4), np.dtype('float32'))
    a1_dup = core.DShapedArray((v1, 4), np.dtype('float32'))
    a2 = core.DShapedArray((v2, 4), np.dtype('float32'))

    self.assertIsInstance(a1, core.ShapedArray)
    self.assertIs(type(a1), core.DShapedArray)
    self.assertIsNot(a1, a1_dup)  # non-interned
    self.assertEqual(a1, a1_dup)
    self.assertNotEqual(a1, a2)
    self.assertEqual(hash(a1), hash(a2))
    self.assertNotIn(core.DShapedArray, core.aval_mapping_handlers)

    # Updating to all-static int shape collapses back to ShapedArray.
    s = a1.update(shape=(3, 4))
    self.assertIs(type(s), core.ShapedArray)
    self.assertEqual(s.shape, (3, 4))

    # Tangent / cotangent / weak_type updates stay DShapedArray.
    ai = core.DShapedArray((v1,), np.dtype('int32'))
    self.assertIs(type(ai.to_tangent_aval()), core.DShapedArray)
    self.assertEqual(ai.to_tangent_aval().dtype, jax.dtypes.float0)
    self.assertIs(type(a1.to_ct_aval()), core.DShapedArray)
    aw = a1.update_weak_type(True)
    self.assertIs(type(aw), core.DShapedArray)
    self.assertTrue(aw.weak_type)

    # Tracer __eq__ and __hash__ never emit traced comparisons.
    with config.dynamic_shapes(True), config.enable_checks(True):
      def f(x, s1, e1, s2, e2):
        u = x[s1:e1]
        v = x[s2:e2]
        au, av = core.typeof(u), core.typeof(v)
        self.assertEqual(au, core.typeof(x[s1:e1]))
        self.assertNotEqual(au, av)
        _ = hash(au), hash(av)
        return u.sum() + v.sum()
      jaxpr = jax.make_jaxpr(f)(
          jnp.ones(8, jnp.float32), jnp.int32(1), jnp.int32(3),
          jnp.int32(2), jnp.int32(6))
      core.check_jaxpr(jaxpr.jaxpr)
      self.assertNotIn('eq', [e.primitive.name for e in jaxpr.jaxpr.eqns])

  def test_check_jaxpr_rejects_ill_typed_dshaped(self):
    v_x = core.Var(core.ShapedArray((8,), np.dtype('float32')))
    v_s = core.Var(core.ShapedArray((), np.dtype('int32')))
    v_unbound = core.Var(core.ShapedArray((), np.dtype('int32')))
    v_out = core.Var(core.DShapedArray((v_unbound,), np.dtype('float32')))
    eqn = core.new_jaxpr_eqn(
        [v_x, v_s, v_s], [v_out], slicing.dyn_slice_1d_p, dict(axis=0),
        core.no_effects)
    bad_jaxpr = core.Jaxpr([], [v_x, v_s], [v_out], [eqn], core.no_effects,
                           core.DebugInfo('test', 'test', ('x', 's'), ('out',)))
    with self.assertRaisesRegex(core.JaxprTypeError, 'unbound axis size'):
      core.check_jaxpr(bad_jaxpr)

    v_float = core.Var(core.ShapedArray((), np.dtype('float32')))
    v_bad = core.Var(core.DShapedArray((v_float,), np.dtype('float32')))
    bad_jaxpr2 = core.Jaxpr([], [v_float, v_bad], [v_float], [], core.no_effects,
                            core.DebugInfo('test', 'test', ('f', 'b'), ('out',)))
    with self.assertRaisesRegex(core.JaxprTypeError, 'invalid axis size'):
      core.check_jaxpr(bad_jaxpr2)

  def test_var_sharing_and_no_cache_leak(self):
    with config.dynamic_shapes(True), config.enable_checks(True):
      # ragged_tgmm: x[s:e] and dy[s:e] must share the exact same Var.
      x = jnp.ones((10, 4), jnp.float32)
      dy = jnp.ones((10, 5), jnp.float32)
      tgmm_jaxpr = jax.make_jaxpr(ragged_tgmm)(x, dy, jnp.int32(2), jnp.int32(7))
      core.check_jaxpr(tgmm_jaxpr.jaxpr)
      _assert_no_escaped_dshaped(tgmm_jaxpr.jaxpr)
      slice_len_eqns = [e for e in tgmm_jaxpr.jaxpr.eqns
                        if e.primitive is slicing.slice_len_p]
      slice_eqns = [e for e in tgmm_jaxpr.jaxpr.eqns
                    if e.primitive is slicing.dyn_slice_1d_p]
      self.assertLen(slice_len_eqns, 1)
      self.assertLen(slice_eqns, 2)
      n_var = slice_len_eqns[0].outvars[0]
      self.assertIsInstance(n_var, core.Var)
      self.assertIs(type(slice_eqns[0].outvars[0].aval), core.DShapedArray)
      self.assertIs(type(slice_eqns[1].outvars[0].aval), core.DShapedArray)
      self.assertIs(slice_eqns[0].outvars[0].aval.shape[0], n_var)
      self.assertIs(slice_eqns[1].outvars[0].aval.shape[0], n_var)
      # Pretty-printing prints the shared symbolic Var cleanly.
      rendered = str(tgmm_jaxpr)
      self.assertIn('slice_len', rendered)
      self.assertIn('dyn_slice_1d', rendered)

      # kv_attn: k[:, :pos] and v[:, :pos] (with Literal 0 start) share same Var.
      q = jnp.ones((2, 4), jnp.float32)
      k = jnp.ones((2, 12, 4), jnp.float32)
      v = jnp.ones((2, 12, 4), jnp.float32)
      kv_jaxpr = jax.make_jaxpr(kv_attn)(q, k, v, jnp.int32(5))
      core.check_jaxpr(kv_jaxpr.jaxpr)
      _assert_no_escaped_dshaped(kv_jaxpr.jaxpr)
      kv_len_eqns = [e for e in kv_jaxpr.jaxpr.eqns
                     if e.primitive is slicing.slice_len_p]
      kv_slice_eqns = [e for e in kv_jaxpr.jaxpr.eqns
                       if e.primitive is slicing.dyn_slice_1d_p]
      self.assertLen(kv_len_eqns, 1)
      self.assertLen(kv_slice_eqns, 2)
      kv_n = kv_len_eqns[0].outvars[0]
      self.assertIs(kv_slice_eqns[0].outvars[0].aval.shape[1], kv_n)
      self.assertIs(kv_slice_eqns[1].outvars[0].aval.shape[1], kv_n)

      # WeakValueDictionary must not retain any DynamicJaxprTracers or frames.
      gc.collect()
      live_vars = {t.val for t in list(slicing._slice_len_cache.values())}
      self.assertNotIn(n_var, live_vars)
      self.assertNotIn(kv_n, live_vars)

  @parameterized.parameters((1, 5), (0, 8), (3, 3), (6, 2))
  def test_ragged_reduce_sum_jaxpr_and_grad(self, s, e):
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((8, 4), dtype=np.float32))
    w = jnp.asarray(rng.standard_normal((4,), dtype=np.float32))
    s_a, e_a = jnp.int32(s), jnp.int32(e)

    with config.dynamic_shapes(True), config.enable_checks(True):
      jaxpr = jax.make_jaxpr(ragged_reduce_sum)(x, s_a, e_a)
      core.check_jaxpr(jaxpr.jaxpr)
      _assert_no_escaped_dshaped(jaxpr.jaxpr)
      (out,) = _eval_closed_jaxpr(jaxpr, x, s_a, e_a)
      ref = ragged_reduce_sum_ref(x, s_a, e_a)
      self.assertAllClose(out, ref, atol=1e-5, rtol=1e-5)

      loss = lambda x, s, e: jnp.sum(ragged_reduce_sum(x, s, e) * w)
      loss_ref = lambda x, s, e: jnp.sum(ragged_reduce_sum_ref(x, s, e) * w)
      grad_jaxpr = jax.make_jaxpr(jax.grad(loss))(x, s_a, e_a)
      core.check_jaxpr(grad_jaxpr.jaxpr)
      _assert_no_escaped_dshaped(grad_jaxpr.jaxpr)
      (gx_eval,) = _eval_closed_jaxpr(grad_jaxpr, x, s_a, e_a)
      with jax.disable_jit():
        gx_eager = jax.grad(loss)(x, s_a, e_a)
      gx_ref = jax.grad(loss_ref)(x, s_a, e_a)
      self.assertAllClose(gx_eval, gx_ref, atol=1e-5, rtol=1e-5)
      self.assertAllClose(gx_eager, gx_ref, atol=1e-5, rtol=1e-5)

  @parameterized.parameters((2, 7), (0, 10), (4, 4))
  def test_ragged_tgmm_jaxpr_and_grad(self, s, e):
    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.standard_normal((10, 3), dtype=np.float32))
    dy = jnp.asarray(rng.standard_normal((10, 5), dtype=np.float32))
    cot = jnp.asarray(rng.standard_normal((3, 5), dtype=np.float32))
    s_a, e_a = jnp.int32(s), jnp.int32(e)

    with config.dynamic_shapes(True), config.enable_checks(True):
      jaxpr = jax.make_jaxpr(ragged_tgmm)(x, dy, s_a, e_a)
      core.check_jaxpr(jaxpr.jaxpr)
      (out,) = _eval_closed_jaxpr(jaxpr, x, dy, s_a, e_a)
      self.assertAllClose(out, ragged_tgmm_ref(x, dy, s_a, e_a), atol=1e-5)

      loss = lambda x, dy, s, e: jnp.sum(ragged_tgmm(x, dy, s, e) * cot)
      loss_ref = lambda x, dy, s, e: jnp.sum(ragged_tgmm_ref(x, dy, s, e) * cot)
      gj = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1)))(x, dy, s_a, e_a)
      core.check_jaxpr(gj.jaxpr)
      gx, gdy = _eval_closed_jaxpr(gj, x, dy, s_a, e_a)
      gx_ref, gdy_ref = jax.grad(loss_ref, argnums=(0, 1))(x, dy, s_a, e_a)
      self.assertAllClose(gx, gx_ref, atol=1e-5)
      self.assertAllClose(gdy, gdy_ref, atol=1e-5)

  @parameterized.parameters(0, 1, 5, 10)
  def test_kv_attn_jaxpr_and_grad(self, pos):
    rng = np.random.default_rng(2)
    q = jnp.asarray(rng.standard_normal((2, 4), dtype=np.float32))
    k = jnp.asarray(rng.standard_normal((2, 10, 4), dtype=np.float32))
    v = jnp.asarray(rng.standard_normal((2, 10, 4), dtype=np.float32))
    cot = jnp.asarray(rng.standard_normal((2, 4), dtype=np.float32))
    pos_a = jnp.int32(pos)

    with config.dynamic_shapes(True), config.enable_checks(True):
      jaxpr = jax.make_jaxpr(kv_attn)(q, k, v, pos_a)
      core.check_jaxpr(jaxpr.jaxpr)
      _assert_no_escaped_dshaped(jaxpr.jaxpr)
      (out,) = _eval_closed_jaxpr(jaxpr, q, k, v, pos_a)
      ref = kv_attn_ref(q, k, v, pos_a)
      self.assertAllClose(out, ref, atol=1e-5, rtol=1e-5)

      loss = lambda q, k, v, p: jnp.sum(kv_attn(q, k, v, p) * cot)
      loss_ref = lambda q, k, v, p: jnp.sum(kv_attn_ref(q, k, v, p) * cot)
      gj = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1, 2)))(q, k, v, pos_a)
      core.check_jaxpr(gj.jaxpr)
      _assert_no_escaped_dshaped(gj.jaxpr)
      gq, gk, gv = _eval_closed_jaxpr(gj, q, k, v, pos_a)
      with jax.disable_jit():
        gq_e, gk_e, gv_e = jax.grad(loss, argnums=(0, 1, 2))(q, k, v, pos_a)
      gq_ref, gk_ref, gv_ref = jax.grad(loss_ref, argnums=(0, 1, 2))(q, k, v, pos_a)
      for got, got_e, exp in [(gq, gq_e, gq_ref), (gk, gk_e, gk_ref), (gv, gv_e, gv_ref)]:
        self.assertTrue(np.all(np.isfinite(got)))
        self.assertAllClose(got, exp, atol=1e-5, rtol=1e-5)
        self.assertAllClose(got_e, exp, atol=1e-5, rtol=1e-5)

  @parameterized.parameters(
      ((0, 3, 7), (3, 7, 10)),
      ((1, 4, 4), (4, 4, 9)),  # includes empty middle document
  )
  def test_packed_causal_attn_jaxpr_and_grad(self, starts, ends):
    rng = np.random.default_rng(3)
    q = jnp.asarray(rng.standard_normal((10, 4), dtype=np.float32))
    k = jnp.asarray(rng.standard_normal((10, 4), dtype=np.float32))
    v = jnp.asarray(rng.standard_normal((10, 4), dtype=np.float32))
    w_out = jnp.asarray(rng.standard_normal((4, 3), dtype=np.float32))
    cot = jnp.asarray(rng.standard_normal((3,), dtype=np.float32))
    s_t = tuple(jnp.int32(s) for s in starts)
    e_t = tuple(jnp.int32(e) for e in ends)

    with config.dynamic_shapes(True), config.enable_checks(True):
      jaxpr = jax.make_jaxpr(packed_causal_attn)(q, k, v, w_out, s_t, e_t)
      core.check_jaxpr(jaxpr.jaxpr)
      _assert_no_escaped_dshaped(jaxpr.jaxpr)
      self.assertIn(lax_internal.dyn_concatenate_p,
                    [e.primitive for e in jaxpr.jaxpr.eqns])
      (out,) = _eval_closed_jaxpr(jaxpr, q, k, v, w_out, *s_t, *e_t)
      ref = packed_causal_attn_ref(q, k, v, w_out, s_t, e_t)
      self.assertAllClose(out, ref, atol=1e-5, rtol=1e-5)

      loss = lambda q, k, v, w, s, e: jnp.sum(packed_causal_attn(q, k, v, w, s, e) * cot)
      loss_ref = lambda q, k, v, w, s, e: jnp.sum(packed_causal_attn_ref(q, k, v, w, s, e) * cot)
      gj = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1, 2, 3)))(q, k, v, w_out, s_t, e_t)
      core.check_jaxpr(gj.jaxpr)
      _assert_no_escaped_dshaped(gj.jaxpr)
      grads_eval = _eval_closed_jaxpr(gj, q, k, v, w_out, *s_t, *e_t)
      with jax.disable_jit():
        grads_eager = jax.grad(loss, argnums=(0, 1, 2, 3))(q, k, v, w_out, s_t, e_t)
      grads_ref = jax.grad(loss_ref, argnums=(0, 1, 2, 3))(q, k, v, w_out, s_t, e_t)
      for ge, gg, gr in zip(grads_eval, grads_eager, grads_ref):
        self.assertAllClose(ge, gr, atol=1e-5, rtol=1e-5)
        self.assertAllClose(gg, gr, atol=1e-5, rtol=1e-5)

  def test_ragged_a2a_jaxpr_and_grad(self):
    rng = np.random.default_rng(4)
    send = jnp.asarray(rng.standard_normal((3, 9, 4), dtype=np.float32))
    cot = jnp.asarray(rng.standard_normal((3, 4), dtype=np.float32))
    # Include empty slices such as (2, 2).
    starts = tuple(tuple(jnp.int32(v) for v in row)
                   for row in ((0, 2, 2), (1, 4, 7), (0, 0, 5)))
    ends = tuple(tuple(jnp.int32(v) for v in row)
                 for row in ((2, 2, 6), (4, 7, 9), (0, 5, 8)))
    flat_idx = [v for row in (*starts, *ends) for v in row]

    with config.dynamic_shapes(True), config.enable_checks(True):
      jaxpr = jax.make_jaxpr(ragged_a2a)(send, starts, ends)
      core.check_jaxpr(jaxpr.jaxpr)
      _assert_no_escaped_dshaped(jaxpr.jaxpr)
      self.assertIn(lax_internal.dyn_concatenate_p,
                    [e.primitive for e in jaxpr.jaxpr.eqns])
      (out,) = _eval_closed_jaxpr(jaxpr, send, *flat_idx)
      ref = ragged_a2a_ref(send, starts, ends)
      self.assertAllClose(out, ref, atol=1e-5, rtol=1e-5)

      loss = lambda b, s, e: jnp.sum(ragged_a2a(b, s, e) * cot)
      loss_ref = lambda b, s, e: jnp.sum(ragged_a2a_ref(b, s, e) * cot)
      gj = jax.make_jaxpr(jax.grad(loss))(send, starts, ends)
      core.check_jaxpr(gj.jaxpr)
      _assert_no_escaped_dshaped(gj.jaxpr)
      (gb_eval,) = _eval_closed_jaxpr(gj, send, *flat_idx)
      with jax.disable_jit():
        gb_eager = jax.grad(loss)(send, starts, ends)
      gb_ref = jax.grad(loss_ref)(send, starts, ends)
      self.assertAllClose(gb_eval, gb_ref, atol=1e-5, rtol=1e-5)
      self.assertAllClose(gb_eager, gb_ref, atol=1e-5, rtol=1e-5)

  def test_grad_map_remat3_ragged_tgmm(self):
    rng = np.random.default_rng(5)
    x = jnp.asarray(rng.standard_normal((12, 3), dtype=np.float32))
    dy = jnp.asarray(rng.standard_normal((12, 4), dtype=np.float32))
    starts = jnp.array([0, 3, 7, 7], dtype=jnp.int32)
    ends = jnp.array([3, 7, 7, 12], dtype=jnp.int32)
    cots = jnp.asarray(rng.standard_normal((4, 3, 4), dtype=np.float32))

    def loss(x, dy, starts, ends):
      @jax.checkpoint
      def body(se):
        s, e = se
        return ragged_tgmm(x, dy, s, e)
      return jnp.sum(lax.map(body, (starts, ends)) * cots)

    def loss_ref(x, dy, starts, ends):
      def body(se):
        s, e = se
        return ragged_tgmm_ref(x, dy, s, e)
      return jnp.sum(lax.map(body, (starts, ends)) * cots)

    with (config.dynamic_shapes(True), config.remat3(True),
          config.custom_vjp3(True), config.custom_jvp3(True),
          config.enable_checks(True)):
      gj = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1)))(x, dy, starts, ends)
      core.check_jaxpr(gj.jaxpr)
      _assert_no_escaped_dshaped(gj.jaxpr)
      with jax.disable_jit():
        gx, gdy = jax.grad(loss, argnums=(0, 1))(x, dy, starts, ends)
    gx_ref, gdy_ref = jax.grad(loss_ref, argnums=(0, 1))(x, dy, starts, ends)
    self.assertAllClose(gx, gx_ref, atol=1e-5, rtol=1e-5)
    self.assertAllClose(gdy, gdy_ref, atol=1e-5, rtol=1e-5)

  def test_grad_map_remat3_kv_attn(self):
    rng = np.random.default_rng(6)
    qs = jnp.asarray(rng.standard_normal((4, 2, 4), dtype=np.float32))
    k = jnp.asarray(rng.standard_normal((2, 10, 4), dtype=np.float32))
    v = jnp.asarray(rng.standard_normal((2, 10, 4), dtype=np.float32))
    poss = jnp.array([0, 3, 6, 10], dtype=jnp.int32)
    cots = jnp.asarray(rng.standard_normal((4, 2, 4), dtype=np.float32))

    def loss(qs, k, v, poss):
      @jax.checkpoint
      def body(qp):
        qi, pos = qp
        return kv_attn(qi, k, v, pos)
      return jnp.sum(lax.map(body, (qs, poss)) * cots)

    def loss_ref(qs, k, v, poss):
      def body(qp):
        qi, pos = qp
        return kv_attn_ref(qi, k, v, pos)
      return jnp.sum(lax.map(body, (qs, poss)) * cots)

    with (config.dynamic_shapes(True), config.remat3(True),
          config.custom_vjp3(True), config.custom_jvp3(True),
          config.enable_checks(True)):
      gj = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1, 2)))(qs, k, v, poss)
      core.check_jaxpr(gj.jaxpr)
      _assert_no_escaped_dshaped(gj.jaxpr)
      with jax.disable_jit():
        gqs, gk, gv = jax.grad(loss, argnums=(0, 1, 2))(qs, k, v, poss)
    gqs_ref, gk_ref, gv_ref = jax.grad(loss_ref, argnums=(0, 1, 2))(qs, k, v, poss)
    self.assertAllClose(gqs, gqs_ref, atol=1e-5, rtol=1e-5)
    self.assertAllClose(gk, gk_ref, atol=1e-5, rtol=1e-5)
    self.assertAllClose(gv, gv_ref, atol=1e-5, rtol=1e-5)

  def test_scan_boundary_rejects_unrematted_grad_and_escaped_dshaped(self):
    x = jnp.ones((8, 3), jnp.float32)
    dy = jnp.ones((8, 4), jnp.float32)
    starts = jnp.array([0, 3], dtype=jnp.int32)
    ends = jnp.array([3, 8], dtype=jnp.int32)

    def unrematted_loss(x, dy, starts, ends):
      return jnp.sum(lax.map(lambda se: ragged_tgmm(x, dy, se[0], se[1]),
                             (starts, ends)))

    with (config.dynamic_shapes(True), config.remat3(True),
          config.enable_checks(True)):
      # Forward map without remat is fine (per-step output is static [3, 4]).
      fwd_j = jax.make_jaxpr(unrematted_loss)(x, dy, starts, ends)
      core.check_jaxpr(fwd_j.jaxpr)

      # Backward WITHOUT remat must fail (dynamic-shaped residuals in scan).
      with self.assertRaisesRegex(TypeError, 'Dynamic-shaped residuals'):
        jax.make_jaxpr(jax.grad(unrematted_loss))(x, dy, starts, ends)

      # Dynamic-shaped scan output must fail.
      with self.assertRaises(TypeError):
        jax.make_jaxpr(lambda x, starts, ends: lax.map(
            lambda se: x[se[0]:se[1]], (starts, ends)))(x, starts, ends)

      # Dynamic-shaped scan carry must fail.
      with self.assertRaises(TypeError):
        jax.make_jaxpr(lambda x, s, e: lax.scan(
            lambda c, _: (c + 1.0, 0.0), x[s:e], None, length=2)[1])(
                x, jnp.int32(1), jnp.int32(4))

  def test_inner_jit_and_stdlib_functions(self):
    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.standard_normal((10,), dtype=np.float32))
    s, e = jnp.int32(2), jnp.int32(8)

    @partial(jax.jit, static_argnames=('scale',))
    def user_helper(u, *, scale=2.0):
      return jnp.sum(jax.nn.softmax(u * scale) * jnp.cumsum(u))

    @partial(jax.jit, inline=api.Inline.JAX_EARLY)
    def early_inline_static_io(x, s, e):
      return jnp.sum(x[s:e] * 3.0)

    def combined(x, s, e):
      u = x[s:e]
      return (user_helper(u, scale=1.5)
              + jax.nn.logmeanexp(u)
              + jnp.var(u)
              + early_inline_static_io(x, s, e))

    def combined_ref(u):
      return (user_helper(u, scale=1.5)
              + jax.nn.logmeanexp(u)
              + jnp.var(u)
              + jnp.sum(u * 3.0))

    for use_cjvp3 in (False, True):
      with (config.dynamic_shapes(True), config.remat3(True),
            config.custom_jvp3(use_cjvp3), config.enable_checks(True)):
        jaxpr = jax.make_jaxpr(combined)(x, s, e)
        core.check_jaxpr(jaxpr.jaxpr)
        _assert_no_escaped_dshaped(jaxpr.jaxpr)
        # All inner jits taking dynamic-shaped args (and JAX_EARLY) inlined.
        jit_names = {eq.params['name'] for eq in jaxpr.jaxpr.eqns
                     if eq.primitive.name == 'jit'}
        self.assertTrue(jit_names.isdisjoint({
            'user_helper', 'softmax', 'cumsum', 'logmeanexp', '_var', '_mean',
            'early_inline_static_io'}), jit_names)
        (out,) = _eval_closed_jaxpr(jaxpr, x, s, e)
        ref = combined_ref(x[2:8])
        self.assertAllClose(out, ref, atol=1e-5, rtol=1e-5)

        gj = jax.make_jaxpr(jax.grad(combined))(x, s, e)
        core.check_jaxpr(gj.jaxpr)
        _assert_no_escaped_dshaped(gj.jaxpr)
        (gx,) = _eval_closed_jaxpr(gj, x, s, e)
        with jax.disable_jit():
          gx_eager = jax.grad(combined)(x, s, e)
        gu_ref = jax.grad(combined_ref)(x[2:8])
        gx_ref = jnp.zeros_like(x).at[2:8].set(gu_ref)
        self.assertAllClose(gx, gx_ref, atol=1e-5, rtol=1e-5)
        self.assertAllClose(gx_eager, gx_ref, atol=1e-5, rtol=1e-5)

    # Explicit compiler_options on inner jit with DShapedArray must raise.
    bad_inner = jax.jit(lambda u: u.sum(),
                        compiler_options={'xla_cpu_enable_fast_math': True})
    with config.dynamic_shapes(True):
      with self.assertRaises(NotImplementedError):
        jax.make_jaxpr(lambda x, s, e: bad_inner(x[s:e]))(x, s, e)

  def test_eager_execution_including_empty_slices(self):
    rng = np.random.default_rng(8)
    x = jnp.asarray(rng.standard_normal((6, 3), dtype=np.float32))
    dy = jnp.asarray(rng.standard_normal((6, 2), dtype=np.float32))
    q = jnp.asarray(rng.standard_normal((2, 4), dtype=np.float32))
    k = jnp.asarray(rng.standard_normal((2, 6, 4), dtype=np.float32))
    v = jnp.asarray(rng.standard_normal((2, 6, 4), dtype=np.float32))

    with config.dynamic_shapes(True), config.enable_checks(True):
      # Direct Python eager execution (empty [2:2], non-empty [1:4], pos=0).
      self.assertAllClose(ragged_reduce_sum(x, 2, 2), jnp.zeros((3,), jnp.float32))
      self.assertAllClose(ragged_reduce_sum(x, 1, 4), x[1:4].sum(0), atol=1e-5)
      self.assertAllClose(ragged_tgmm(x, dy, 2, 2), jnp.zeros((3, 2), jnp.float32))
      self.assertAllClose(ragged_tgmm(x, dy, 1, 5), x[1:5].T @ dy[1:5], atol=1e-5)
      self.assertAllClose(kv_attn(q, k, v, 0), jnp.zeros((2, 4), jnp.float32))
      self.assertAllClose(kv_attn(q, k, v, 4), kv_attn_ref(q, k, v, 4), atol=1e-5)

      # Direct slice_len / dyn_slice_1d / dyn_slice_add_1d / dyn_concatenate eager.
      n0 = slicing.slice_len(jnp.int32(2), jnp.int32(2), 6)
      self.assertEqual(int(n0), 0)
      empty = slicing.dyn_slice_1d(x, jnp.int32(2), n0, axis=0)
      self.assertEqual(empty.shape, (0, 3))
      scat0 = slicing.dyn_slice_add_1d_p.bind(
          empty, jnp.int32(2), n0, axis=0, orig_shape=x.shape)
      self.assertAllClose(scat0, jnp.zeros_like(x))

      # Under jax.disable_jit(), including empty slices and pos=0.
      with jax.disable_jit():
        self.assertAllClose(ragged_reduce_sum(x, 2, 2), jnp.zeros((3,), jnp.float32))
        self.assertAllClose(kv_attn(q, k, v, 0), jnp.zeros((2, 4), jnp.float32))
        self.assertAllClose(
            jax.grad(lambda x: ragged_reduce_sum(x, jnp.int32(2), jnp.int32(2)).sum())(x),
            jnp.zeros_like(x))
        gq0, gk0, gv0 = jax.grad(
            lambda q, k, v: kv_attn(q, k, v, jnp.int32(0)).sum(),
            argnums=(0, 1, 2))(q, k, v)
        self.assertAllClose(gq0, jnp.zeros_like(q))
        self.assertAllClose(gk0, jnp.zeros_like(k))
        self.assertAllClose(gv0, jnp.zeros_like(v))


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
