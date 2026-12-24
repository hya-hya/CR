"""移动端技能网络。所有输入只取本拍可见实体和己方选择器。"""
import numpy as np

# 训练、导出和端上共享这两条分支的输入、隐层和输出宽度。
RESIDUALS = {"decision_residual": (64, 256, 127), "place_residual": (96, 384, 576)}


def residual_shapes(name):
    inputs, hidden, outputs = RESIDUALS[name]
    prefix = "forms." + name
    return {prefix + ".0.weight": (hidden, inputs), prefix + ".0.bias": (hidden,),
            prefix + ".2.weight": (outputs, hidden)}


def has_residuals(weights):
    keys = {k for k in weights if k.startswith(("forms.decision_residual.", "forms.place_residual."))}
    if not keys:
        return False
    shapes = {k: shape for name in RESIDUALS for k, shape in residual_shapes(name).items()}
    if keys != shapes.keys() or any(weights[k].shape != shape or weights[k].dtype != np.float32
                                    or not np.isfinite(weights[k]).all() for k, shape in shapes.items()):
        raise ValueError("扩容分支权重缺失、形状错误或含非有限值")
    return True


def silu(x):
    return x / (1 + np.exp(-np.clip(x, -60, 60)))


def features(raw, cards, deck, towers):
    own = raw["players"][1]
    extra = np.zeros(112, np.int32)
    for row in own["hand"]:
        extra[row["handIndex"]] = row["cardParameter"] & 15
    extra[4:7] = [cards[c] for c in deck[:3]]
    controllers = own.get("abilityRuntime")
    oid = None
    if controllers is None:
        extra[7] = -1
    elif controllers:
        if len(controllers) != 1:
            raise ValueError("速猪技能控制器冲突")
        a = controllers[0]
        if (a["actionDataGlobalId"] != 1171272209 or a["actionDataName"] != "Musketeer_hero_Ability"
                or a["selectedCharacterDataGlobalId"] != 130283371 or a["elixirCost"] != 3):
            raise ValueError("英雄火枪手的技能身份或费用不符")
        extra[7:9] = a["buttonState"], a["remainingChargesRaw"]
        extra[13:15] = a["elixirCost"], a["remainingCooldownMs"]
        members = a["championObjectIds"]
        if len(members) == 1:
            oid = members[0]
    for obj in raw["objects"]:
        if obj.get("null") or (obj["hp"] or 0) <= 0 or (obj["maxHp"] or 0) <= 0:
            continue
        o, x, y = obj["owner"], obj["x"], obj["y"]
        if o not in (0, 1) or (obj["cardId"] == -1 and (o, x, y) in towers):
            continue
        cell = min(5, max(0, x//3000)) + 6 * min(7, max(0, y//4000))
        extra[16 + 48*(o != 1) + cell] += obj["hp"]
        if oid and obj["nativeObjectId"] == oid:
            if o != 1 or obj["dataGlobalId"] != 130283371 or extra[12]:
                raise ValueError("技能施法者身份冲突")
            extra[9:13] = x, y, obj["hp"], obj["maxHp"]
    if (extra[12] > 0 and extra[7] in (2, 4) and extra[8] == 1 and extra[14] == 0
            and own["elixirRaw"] >= extra[13]*10000):
        extra[15] = 1
    return extra, oid if extra[15] else None


def scores(policy, board, extra, cards, gate, logits, context):
    hand = policy.w["forms.identity.weight"][board[2:6] + 124 * extra[:4]]
    equipped = policy.w["forms.equipment.weight"][extra[4:7]]
    status = extra[7:16] / np.array([15,15,18000,32000,4000,4000,10,1000,1], np.float32)
    x = np.concatenate((context, hand.ravel(), equipped.ravel(), status, np.log1p(extra[16:] / 1000))).astype(np.float32)
    z = silu(policy.norm(policy.linear(x, "forms.scene.0"), "forms.scene.1"))
    z = silu(policy.linear(z, "forms.scene.3"))
    out = output(policy, z, "forms.decision", "forms.decision_residual")
    joint = np.full(124, -np.inf, np.float32)
    joint[0] = 0
    if extra[15]:
        joint[1] = gate + out[1]
    if cards:
        normal = logits + out[3:][cards]
        joint[cards] = gate + out[0] + normal - np.logaddexp.reduce(normal)
    return joint, z, hand


def placement_hidden(policy, z, identity):
    return silu(policy.linear(np.concatenate((z, identity)), "forms.place.0"))


def output(policy, x, base, branch):
    result = policy.linear(x, base)
    if policy.expanded:
        result += policy.w[branch + ".2.weight"] @ silu(policy.linear(x, branch + ".0"))
    return result


def placement_output(policy, hidden):
    return output(policy, hidden, "forms.place.2", "forms.place_residual").reshape(32, 18)


def placement(policy, z, hand, slot):
    hidden = placement_hidden(policy, z, hand[slot])
    return placement_output(policy, hidden)
