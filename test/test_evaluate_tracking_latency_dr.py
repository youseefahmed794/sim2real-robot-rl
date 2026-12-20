"""Bounded smoke and contract checks for scripts/evaluate_tracking_latency_dr.py."""

import json
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("torch")

from scripts.evaluate_tracking_latency_dr import run_benchmark


def test_seeded_tracking_latency_dr_pipeline_contract(tmp_path):
    json_out = tmp_path / "benchmark.json"
    md_out = tmp_path / "EVALUATION.md"

    payload = run_benchmark(
        ppo_steps=64,
        ppo_rollout_len=32,
        ppo_seeds=[42],
        dr_episodes=1,
        latency_episodes=1,
        tracking_seeds=[42],
        tracking_steps=20,
        eval_max_steps=20,
        json_out=json_out,
        md_out=md_out,
        update_ablation=False,
    )

    assert json_out.is_file() and md_out.is_file()
    parsed = json.loads(json_out.read_text())
    assert parsed["schema_version"] == 1

    # Verify optimizer steps and non-zero parameter updates on both PPO conditions
    for cond in ("ppo_nominal", "ppo_dr"):
        prov = parsed["ppo_training_provenance"][cond]
        assert len(prov) == 1
        assert prov[0]["optimizer_steps"] > 0
        deltas = prov[0]["parameter_l2_deltas_from_seed_init"]
        assert deltas["actor"] > 0.0 and deltas["critic"] > 0.0

    # Verify Axis 1 profiles
    expected_profiles = {
        "vx_0.00_stand", "vx_0.30_slow", "vx_0.50_nominal",
        "vx_0.60_fast", "vx_0.50_to_0.00_stop",
    }
    assert set(parsed["axis1_velocity_heading_tracking"].keys()) == expected_profiles

    # Verify Axis 2 discrete delay step mapping (0..5 steps at dt=0.008s)
    lat = parsed["axis2_action_latency_sweep"]
    assert [v["delay_steps"] for v in lat.values()] == [0, 1, 2, 3, 4, 5]

    # Verify Axis 3 covers all 6 configured suites with Schema-2 velocity metrics
    expected_suites = {
        "nominal", "low_friction", "high_friction",
        "heavy_payload", "high_latency", "strong_push",
    }
    assert set(parsed["axis3_domain_randomization_suites"].keys()) == expected_suites
    for s_data in parsed["axis3_domain_randomization_suites"].values():
        assert s_data["tracking_trot"]["velocity_metrics_schema_version"] == 2
        assert s_data["legacy_trot"]["velocity_metrics_schema_version"] == 2
