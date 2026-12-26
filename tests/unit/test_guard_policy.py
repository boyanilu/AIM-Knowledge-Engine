from __future__ import annotations

from aimlab.sag.guard import GuardLevel, GuardPolicy, GuardText, GuardVerdict


def test_review_policy_can_pass_or_block() -> None:
    verdict = GuardVerdict(level=GuardLevel.REVIEW)

    assert GuardPolicy(on_review="pass").rejects(verdict) is False
    assert GuardPolicy(on_review="block").rejects(verdict) is True


def test_score_and_category_rules_only_apply_when_values_exist() -> None:
    policy = GuardPolicy(min_score=0.8, block_categories=("restricted",))

    assert policy.rejects(GuardVerdict(level=GuardLevel.BLOCK)) is True
    assert (
        policy.rejects(
            GuardVerdict(
                level=GuardLevel.BLOCK,
                score=0.7,
                categories=("restricted",),
            )
        )
        is False
    )
    assert (
        policy.rejects(
            GuardVerdict(
                level=GuardLevel.BLOCK,
                score=0.9,
                categories=("allowed",),
            )
        )
        is False
    )


def test_failure_policy_returns_one_verdict_per_input() -> None:
    texts = (GuardText(text="a"), GuardText(text=None))

    opened = GuardPolicy(on_failure="fail_open").on_error(texts, RuntimeError("down"))
    closed = GuardPolicy(on_failure="fail_closed").on_error(texts, RuntimeError("down"))

    assert [item.level for item in opened] == [GuardLevel.PASS, GuardLevel.PASS]
    assert [item.level for item in closed] == [GuardLevel.BLOCK, GuardLevel.BLOCK]
