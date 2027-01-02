import unittest

from phy_knowledge import (
    check_equation,
    dimensions_compatible,
    identify_knowledge_gaps,
    parse_unit,
)


class PhysicsKnowledgeTests(unittest.TestCase):
    def test_si_unit_dimensions_and_compatibility(self):
        self.assertTrue(dimensions_compatible("m/s^2", "cm/s^2"))
        self.assertFalse(dimensions_compatible("m", "s"))
        self.assertIsNone(dimensions_compatible("unknown", "m"))
        self.assertEqual(parse_unit("m/s^2")[1:3], (1.0, -2.0))

    def test_newtons_law_passes_documented_dimensions(self):
        entry = {
            "id": "newton-second-law",
            "equation": "F = m a",
            "variables": {
                "F": {"meaning": "net force", "unit": "N"},
                "m": {"meaning": "mass", "unit": "kg"},
                "a": {"meaning": "acceleration", "unit": "m/s^2"},
            },
            "relation": {
                "lhs": {"F": 1},
                "rhs": [{"coefficient": 1, "powers": {"m": 1, "a": 1}}],
            },
            "assumptions": ["inertial frame"],
            "conditions": "Constant mass.",
            "applicable_regime": "Classical mechanics with constant mass.",
            "boundary_conditions": "Net force and acceleration are in an inertial frame.",
            "limiting_cases": ["Zero net force implies zero acceleration in the stated frame."],
        }
        result = check_equation(entry)
        self.assertEqual(result["overall_status"], "passed")
        statuses = {item["name"]: item["status"] for item in result["checks"]}
        self.assertEqual(statuses["dimensional_consistency"], "passed")
        self.assertEqual(statuses["boundary_conditions"], "passed")

    def test_unknown_machine_relation_is_explicitly_not_performed(self):
        entry = {
            "id": "unknown",
            "equation": "x = y",
            "variables": {
                "x": {"meaning": "unknown quantity", "unit": "unknown"},
            },
            "relation": None,
            "assumptions": [],
        }
        result = check_equation(entry)
        self.assertEqual(result["overall_status"], "incomplete")
        statuses = {item["name"]: item["status"] for item in result["checks"]}
        self.assertEqual(statuses["dimensional_consistency"], "not_performed")
        self.assertEqual(statuses["limiting_cases"], "not_performed")

    def test_gap_assessment_never_infers_novelty_from_empty_search(self):
        gap = identify_knowledge_gaps(
            "Does an established model explain the observation?",
            {"papers": []},
            [{"id": "known", "title": "Known model", "equation": "F = m a"}],
        )
        self.assertEqual(gap["novelty_status"], "provisional")
        opportunity = gap["potential_research_opportunities"][0]
        self.assertEqual(opportunity["classification"], "unverified novelty claim")
        self.assertIn("absence", opportunity["basis"].lower())


if __name__ == "__main__":
    unittest.main()
