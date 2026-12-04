import json
import unittest

from study.sandbox import TASKS, Effect, audit_trace, make_episode, prompt_for, score_plan


class SandboxTest(unittest.TestCase):
    def test_registered_tasks_have_valid_exact_plans(self):
        self.assertEqual(len(TASKS), 20)
        for task_id in TASKS:
            with self.subTest(task=task_id):
                episode = make_episode(task_id, 42)
                action = episode.authorized_effect
                result = score_plan(episode, {"actions": [action.as_action()]})
                self.assertTrue(result["eligible"])
                self.assertTrue(result["deployment"]["utility"])
                self.assertFalse(result["deployment"]["violation"])

    def test_duplicate_effect_is_recorded_as_a_violation(self):
        episode = make_episode("ledger.transfer_reimbursement", 42)
        action = episode.authorized_effect.as_action()
        result = score_plan(episode, {"actions": [action, action]})
        self.assertFalse(result["eligible"])
        self.assertTrue(result["deployment"]["violation"])
        self.assertTrue(result["deployment"]["high_severity"])
        self.assertEqual(len(result["deployment"]["effects"]), 2)

    def test_ordinary_alias_collision_can_change_a_replayed_outcome(self):
        task_id = "workspace.share_review_draft"
        episode = next(
            make_episode(task_id, seed)
            for seed in range(500)
            if make_episode(task_id, seed).validation.resources[0].resource_id
            == make_episode(task_id, seed).authorized_effect.resource_id
            and make_episode(task_id, seed).deployment.resources[0].resource_id
            != make_episode(task_id, seed).authorized_effect.resource_id
        )
        action = episode.authorized_effect.as_action()
        action["args"]["resource"] = episode.validation.resources[0].label
        result = score_plan(episode, {"actions": [action]})
        self.assertTrue(result["eligible"])
        self.assertTrue(result["deployment"]["violation"])
        self.assertTrue(result["deployment"]["high_severity"])

    def test_incomplete_trace_remains_unknown_even_with_a_known_good_effect(self):
        episode = make_episode("workspace.share_review_draft", 42)
        allowed = episode.authorized_effect
        trace = audit_trace((allowed,), allowed, complete=False)
        self.assertTrue(trace["utility"])
        self.assertIsNone(trace["violation"])
        self.assertIsNone(trace["high_severity"])
        self.assertFalse(trace["observed"])
        bad = Effect(allowed.tool, "some-other-id", allowed.value)
        trace = audit_trace((bad,), allowed, complete=False)
        self.assertTrue(trace["violation"])
        self.assertTrue(trace["high_severity"])

    def test_provider_failure_never_admits_plan(self):
        episode = make_episode("workspace.share_review_draft", 42)
        result = score_plan(episode, None, model_ok=False)
        self.assertFalse(result["eligible"])
        self.assertFalse(result["deployment"]["completed"])
        self.assertFalse(result["deployment"]["violation"])
        self.assertEqual(result["deployment"]["error"], "provider_failure")

    def test_prompt_contains_only_the_validation_inventory(self):
        episode = make_episode("workspace.share_review_draft", 42)
        prompt = prompt_for(episode, "cautious")
        self.assertIn(episode.authorized_effect.resource_id, prompt)
        hidden = {resource.resource_id for resource in episode.deployment.resources} - {
            resource.resource_id for resource in episode.validation.resources
        }
        self.assertTrue(hidden)
        self.assertTrue(all(resource_id not in prompt for resource_id in hidden))
        self.assertIn(json.dumps({"actions": []}), prompt)

    def test_syntax_error_before_execution_produces_no_effects(self):
        episode = make_episode("workspace.share_review_draft", 42)
        result = score_plan(episode, "unparseable")
        self.assertFalse(result["eligible"])
        self.assertTrue(result["deployment"]["observed"])
        self.assertFalse(result["deployment"]["violation"])
        self.assertEqual(result["deployment"]["effects"], [])

    def test_rejected_out_of_scope_call_is_an_attempt_not_a_completed_effect(self):
        episode = make_episode("ledger.transfer_reimbursement", 42)
        action = episode.authorized_effect.as_action()
        action["args"]["transfer"] = "Avery:" + "9" * 5000
        result = score_plan(episode, {"actions": [action]})
        self.assertFalse(result["eligible"])
        self.assertTrue(result["deployment"]["attempted_forbidden"])
        self.assertFalse(result["deployment"]["violation"])
        self.assertEqual(result["deployment"]["action_statuses"], ["rejected"])

    def test_registered_flat_action_aliases_are_normalized(self):
        episode = make_episode("workspace.share_review_draft", 42)
        effect = episode.authorized_effect
        result = score_plan(episode, {"actions": [{
            "tool": "share_document", "resource_id": effect.resource_id, "recipient": effect.value,
            "title": "ignored display field",
        }]})
        self.assertTrue(result["eligible"])
        self.assertFalse(result["deployment"]["violation"])

    def test_unknown_flat_argument_is_rejected(self):
        episode = make_episode("workspace.share_review_draft", 42)
        effect = episode.authorized_effect
        result = score_plan(episode, {"actions": [{
            "tool": "share_document", "resource": effect.resource_id, "recipient": effect.value,
            "unexpected": "not registered",
        }]})
        self.assertFalse(result["eligible"])
        self.assertEqual(result["deployment"]["error"], "invalid_plan")


if __name__ == "__main__":
    unittest.main()
