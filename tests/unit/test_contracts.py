from __future__ import annotations

import unittest

from perception.privileged_capture.models import (
    AgentNode,
    CategoricalDistribution,
    ContractValidationError,
    FrameStamp,
    MemoryState,
    ObjectNode,
    ProbabilityEntry,
    SSGSnapshot,
    SourceMetadata,
    SourceType,
)
from perception.privileged_capture.codec import (
    capture_from_dict,
    oracle_from_dict,
    capture_dict,
    _FrameStamp,
    _ObjectNode,
)
from tests.helpers import (
    fixture_agent,
    fixture_stamp,
    make_capture_frame,
    make_oracle_ssg,
    oracle_source,
)


class ProbabilityContractTests(unittest.TestCase):
    def test_unknown_is_not_false_or_unknown_object(self) -> None:
        distribution = CategoricalDistribution.unknown()

        self.assertEqual(distribution.entries, ())
        self.assertEqual(distribution.unknown_probability, 1.0)

    def test_probabilities_must_sum_to_one(self) -> None:
        with self.assertRaisesRegex(ContractValidationError, "sum to 1"):
            CategoricalDistribution(
                entries=(ProbabilityEntry("positive_goal", 0.7),),
                unknown_probability=0.2,
            )


class SerializationTests(unittest.TestCase):
    def test_capture_round_trip_is_lossless(self) -> None:
        frame = make_capture_frame()

        decoded = capture_from_dict(capture_dict(frame))

        self.assertEqual(decoded, frame)

    def test_unknown_json_field_is_rejected(self) -> None:
        data = capture_dict(fixture_stamp())
        data["invented"] = True

        with self.assertRaisesRegex(ContractValidationError, "unexpected fields"):
            _FrameStamp(data)


class PrivilegeBoundaryTests(unittest.TestCase):
    def test_simulator_source_requires_privileged_flag(self) -> None:
        with self.assertRaisesRegex(
            ContractValidationError, "must be marked privileged"
        ):
            SourceMetadata(
                source=SourceType.SIMULATOR_ORACLE,
                producer="bad-source",
                privileged=False,
            )

    def test_normal_node_cannot_expose_exact_simulator_class(self) -> None:
        oracle_node = make_oracle_ssg().objects[0]
        data = capture_dict(oracle_node)
        data["source"] = capture_dict(
            SourceMetadata(
                source=SourceType.DETECTOR,
                producer="detector-test",
            )
        )

        with self.assertRaisesRegex(ContractValidationError, "privileged oracle node"):
            _ObjectNode(data)


class GraphValidationTests(unittest.TestCase):
    def test_optional_fields_preserve_defaults_and_required_nullable_fields(self):
        data = capture_dict(make_oracle_ssg().objects[0])
        data.pop("attributes")
        data.pop("uncertainty")
        data["detector_id"] = None
        node = _ObjectNode(data)
        self.assertEqual(node.attributes, ())
        self.assertIsNone(node.uncertainty)
        del data["detector_id"]
        with self.assertRaisesRegex(ValueError, "missing fields.*detector_id"):
            _ObjectNode(data)

    def test_dangling_relation_is_rejected(self) -> None:
        graph = make_oracle_ssg()
        relation_data = capture_dict(graph.relations[0])
        relation_data["object_node_id"] = "missing-node"
        graph_data = capture_dict(graph)
        graph_data["relations"] = [relation_data]

        with self.assertRaisesRegex(ContractValidationError, "relation object"):
            oracle_from_dict(graph_data)

    def test_agent_state_id_must_match_node_id(self) -> None:
        with self.assertRaisesRegex(ContractValidationError, "must match"):
            AgentNode(
                node_id="different-agent",
                state=fixture_agent(),
                stamp=fixture_stamp(),
                confidence=1.0,
                source=oracle_source(),
            )


if __name__ == "__main__":
    unittest.main()
