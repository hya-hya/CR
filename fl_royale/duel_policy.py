"""让安卓和桌面使用相同的 FAIR 观测、合法落点和动作历史。"""
from __future__ import annotations


class DuelPolicy:
    def __init__(self, environment, observations, actor, *, tensorizer=None):
        from native_runner.training.v4.factory import build_episode_tensorizer_v4

        self.actor = actor
        self.environment = environment
        self.tensorizer = tensorizer if tensorizer is not None else build_episode_tensorizer_v4(environment.episode_config, actor_owner=actor)
        initial = {owner: next(p.elixir_exact for p in obs.players if p.owner == owner)
                   for owner, obs in observations.items()}
        self.observation = observations[actor]
        self.tensorizer.start_episode(self.observation, initial_elixir=initial)
        self.batch = None

    def ordered_inputs(self, schema):
        import numpy as np

        if schema.get("contract") != "fl-royale.ort-v4.v2" or len(schema["inputs"]) != 93:
            raise ValueError("模型与端上观测接口不匹配")
        result = []
        for specification in schema["inputs"][:89]:
            value = self.batch
            for name in specification["name"].split("."):
                value = getattr(value, name)
            source = value.detach().cpu().numpy()
            shape = tuple(specification["shape"])
            dtype = {"float32": "<f4", "int64": "<i8", "uint8": "u1"}[specification["dtype"]]
            if (source.ndim != len(shape) or any(a > b for a, b in zip(source.shape, shape))
                    or (source.shape != shape and not specification["name"].startswith(("active_effects.", "relation_edges.")))):
                raise ValueError(f"观测张量形状超出接口 {specification['name']} {source.shape} → {shape}")
            if shape == source.shape:
                target = np.asarray(source, dtype=dtype)
            else:
                padding = -1 if specification["name"] == "active_effects.parent_index" else 0
                target = np.full(shape, padding, dtype=dtype)
                target[tuple(slice(0, n) for n in source.shape)] = source
            result.append(target.tobytes(order="C"))
        return result

    def decode(self, decision):
        from native_runner.training.v4 import tensorizer as backend
        from native_runner.training.v4.tensors import ActionSequenceV4
        from native_runner.training.v4.decoding import decode_action_sequence_v4

        keys = ("gate", "micro_action_count", "candidate_index", "candidate_uid", "target_cell", "delay_offset_bin")
        sequence = ActionSequenceV4(**{name: backend.torch.tensor([decision[name]], dtype=backend.torch.long)
                                       for name in keys})
        t = self.tensorizer
        decoded = decode_action_sequence_v4(
            sequence, self.batch.candidates, row=0, observation=self.observation,
            catalog=t.catalog, deck=t.deck, card_costs=t.card_costs, ability_id_by_vocab_id=t.ability_id_by_vocab_id,
            horizontal_mirror=t.perspective.horizontal_mirror, hand_slot_permutation=t.perspective.hand_slot_permutation,
            config=t.config, base_latency_ticks=1,
        )
        t.record_action(sequence, self.batch)
        return decoded

    def close(self):
        self.tensorizer.end_episode()
        self.batch = None
