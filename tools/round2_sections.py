"""Produce both publication formats from the audited paired trials."""
import gzip,json
from pathlib import Path
D=Path(__file__).resolve().parents[1]/"evidence/round2"
def trials(name):
    with gzip.open(D/(name+".jsonl.gz"),"rt") as f:return [json.loads(v) for v in f]
def material():
    s=json.loads((D/"analysis.json").read_text())
    names={"base":"基座","old-lora":"上一轮 LoRA","old-rl":"上一轮 RL Token","lora":"第二轮 LoRA","rl":"第二轮 RL · 绝对目标","local-rl":"第二轮 RL · 局部增量","ik":"特权 IK"}
    perf=[["策略","MuJoCo 成功数（95% CI）","SAPIEN 成功数（95% CI）","松手 M / S"]]
    for p,n in names.items():
        a,b=[s["policies"][e][p] for e in ("mujoco","sapien")]
        def score(r):
            lo,hi=r["interval"]
            return f'{r["success"]}/100（{100*lo:.1f}–{100*hi:.1f}%）'
        perf.append([n,score(a),score(b),f'{a["reasons"].get("release",0)} / {b["reasons"].get("release",0)}'])
    pairs=[["策略比较","MuJoCo Δ、转成/转败、p","SAPIEN Δ、转成/转败、p"]]
    for k in ("old-lora/lora","old-rl/rl","lora/rl","rl/local-rl","lora/local-rl","old-rl/local-rl"):
        row=[" → ".join(names[v] for v in k.split("/"))]
        for e in ("mujoco","sapien"):
            v=s["pairs"][e][k]
            row.append(f'{v["delta_pp"]:+.0f} [{v["delta_ci_pp"][0]:.1f}, {v["delta_ci_pp"][1]:.1f}]，{v["gains"]}/{v["losses"]}，{v["p"]:.3g}')
        pairs.append(row)
    diag=[["原种子重放","松手","从未对孔","丢失对孔","插深不足","保持不足","过深","成功"]]
    for p,n in [("base","基座"),("old-lora","原 LoRA"),("old-rl","原 RL Token"),("grip-control","原 LoRA 固定持握")]:
        diag.append([n]+[s["historical"][p]["reasons"].get(k,0) for k in ("release","never_fit","lost_fit","short_depth","short_dwell","overshoot","success")])
    dist=[["引擎与策略","松手","从未对孔","失去对孔","插深不足","保持不足","过深","成功"]]
    for e in ("mujoco","sapien"):
        for p in ("lora","rl","local-rl"):
            r=s["policies"][e][p]["reasons"]
            dist.append([("MuJoCo" if e=="mujoco" else "SAPIEN")+" / "+names[p]]+[r.get(k,0) for k in ("release","never_fit","lost_fit","short_depth","short_dwell","overshoot","success")])
    labels={"release":"提前松手","lost_fit":"对孔后失准","short_depth":"推进不足","never_fit":"从未对孔","short_dwell":"保持不足","overshoot":"过深"}
    cases=[["终止类别","引擎","策略","种子","步数","夹爪 mm","深度 mm","偏心 mm"]]+[[labels[c["reason"]],c["engine"],names[c["policy"]],c["seed"],c["steps"],c["end_grip_mm"],c["end_depth_mm"],c["end_radial_mm"]] for c in s["cases"]]
    align=s["initial_alignment"]
    scope=f'预先锁定种子 2000–2099，每个引擎的 100 组初态由所有策略共享。两个场景进行刚体坐标配准，关节初值最大差 {align["joint_max_rad"]:.2g} rad，插排设定中心差低于 0.001 mm，两个引擎从刚体几何读出的初始插深最大差 {align["physical_depth_max_mm"]:.5f} mm。动作采样键由种子及动作块序号确定。模型仅使用相机、关节状态与提示，特权 IK 可访问孔位。'
    match=s["replay_match"];g=s["historical"]["grip-control"]
    diagnose=f'对原 32 个 MuJoCo 初态逐步重放。与原记录同时吻合的步数和终止状态为基座 {match["base"]}/32、LoRA {match["old-lora"]}/32、RL {match["old-rl"]}/32。另做配对干预，仅将原 LoRA 的夹爪命令固定为 26 mm，其余六轴控制保持原策略，得到 {g["success"]}/32 次成功。'
    diagnose+="上一轮只保存了回合终点。表中逐步失败分类来自本轮重放，对于步数或终止状态不吻合的种子，无法还原当时的完整轨迹。"
    steering=json.loads((D/"steering-intervention.json").read_text())
    for key,name in (("old-lora","原 LoRA"),("old-rl","原 RL")):
        group=[v for v in steering if v["policy"]==key]
        eligible=[v for v in group if v["eligible_step"] is not None]
        diagnose+=f'{name} 的 {len(group)} 个重放超时中，{len(eligible)} 个在结束前具备双片对孔。自首次对孔起仅接管六轴、保留原夹爪命令，恢复 {sum(v["success"] for v in eligible)} 个成功回合。'
    elig=[r for r in steering if r["eligible_step"] is not None]
    if elig and all(r["eligible_step"]==0 for r in elig):
        back=[-1000*v["original_first_aligned_axial_change_m"] for v in elig]
        diagnose+=f'这些回合在复位时就已对孔，原策略第一步反向退出 {min(back):.1f}–{max(back):.1f} mm。原基座 32 次松手中有 31 次发生在第一步。'
    posture=json.loads((D/"posture-shift.json").read_text())["near_socket_fraction_60_80"]
    phase_shift=f'真实训练轨迹 60%–80% 时间段且夹爪命令闭合的窗口中，仿真初态到最近实录姿态的六轴欧氏距离中位数为 {posture["nearest_real_joint_l2_rad_median"]:.3f} rad；仿真第 1 轴有 {posture["fraction_sim_outside_by_axis"][0]:.0%} 超出该片段的 1%–99% 分位范围。这提示局部姿态分布差异，仍需独立实验检验视觉与动作各自的影响。'
    rule='松手阈值为 45 mm。超时依次检查是否曾进入合格窗口但未连续保持三步、是否始终没有两片同时对孔、是否对孔后丢失，以及终态仍对孔但深度不足或过深。'
    phase='逐帧标注真实录像的夹爪开合，在四条录像上复核 28 个双视角锚点，遮挡处的真实插深标为未知。第 4 条整条留出。另在 64 条成功 IK 示范中按两插片几何标记对孔、推进和就位，提取 320 个窗口，其中对孔 92、已对孔待推进 100、就位 128。训练混合 75% 仿真成功窗口和 25% 真实连续持握窗口（候选 2,484 个），从上一轮 Rank 32 继续优化 400 步，微批 4。'
    on=trials("online"); demos=trials("success-replay")
    tok=json.loads((D/"token-loss.json").read_text());updates=on[-1]["updates"]
    train=f'在种子 300–323 的仿真观测上更新 192 维 token，共 {len(tok)} 次重建优化。种子 400–431 另采 {sum(x["success"] for x in demos)}/{len(demos)} 条成功回放。演员先做 150 次示范拟合，再用 48 个在线回合交互 {sum(x["steps"] for x in on)} 步，在线成功 {sum(x["success"] for x in on)} 回合。每批含 8 个示范块和 24 个在线块，共 {updates} 次 critic 更新和 {updates//2} 次演员更新。所有训练和评估种子互斥。'
    held=json.loads((D/"real-holdout.json").read_text())
    prior=json.loads((D.parent/"final-lora-selection.json").read_text())
    prior_mae=prior["candidates"][prior["selected"]]["normalized_mae"]
    phase+=f'同一留出录像的 24 个窗口中，归一化动作 MAE 由 {prior_mae:.4f} 变为 {held["normalized_mae"]:.4f}（下降 {(1-held["normalized_mae"]/prior_mae)*100:.1f}%），第二轮关节 RMSE 为 {held["joint_rmse_rad"]:.4f} rad，夹爪 MAE 为 {1000*held["gripper_mae_m"]:.1f} mm。'
    import csv,re
    from datetime import datetime
    with (D/"gpu.csv").open() as fp:samples=list(csv.reader(fp))[1:]
    end=re.search(r"(\d\d:\d\d:\d\d\.\d+) .*Saving checkpoint at step 399",(D/"lora-train.log").read_text(encoding="utf8")).group(1)
    util=[int(v[1].strip().split()[0]) for v in samples if v[0].split()[1] < end]
    phase+=f'LoRA 优化后段每 5 秒采样，共 {len(util)} 点，GPU 利用率均值 {sum(util)/len(util):.1f}%，最低 {min(util)}%，达到 90% 的采样为 {sum(v>=90 for v in util)}/{len(util)}。采样启动前的步骤没有测量。'
    local=trials("local-online")
    train+=f'补充组共用新 LoRA 和新 token，以实测关节与夹爪为原点，动作单位分别为 0.10 rad 和 0.008 m。参考增量裁剪并乘 0.15，演员在局部坐标学习残差。700 次示范初始化后，每次延迟演员更新追加一批示范拟合。种子 600–647 共 {sum(r["steps"] for r in local)} 个交互步、{sum(r["success"] for r in local)}/48 个成功回合、{local[-1]["updates"]} 次 critic 更新。'
    compare=[]
    for e,v in s["pairs"].items():
        a=v["old-lora/lora"];b=v["old-rl/local-rl"]
        compare.append(f'{"MuJoCo" if e=="mujoco" else "SAPIEN"} 中，新 LoRA 相对上一轮变化 {a["delta_pp"]:+.0f} 个百分点，局部增量 RL 相对上一轮变化 {b["delta_pp"]:+.0f} 个百分点。')
    headline="".join(compare)
    if all(s["policies"][e]["lora"]["success"]>=s["policies"][e]["rl"]["success"] and s["policies"][e]["lora"]["success"]>=s["policies"][e]["local-rl"]["success"] for e in ("mujoco","sapien")):
        headline+="两种 RL 演员在两套引擎上的成功数均未超过直接执行新 LoRA。"
    m,sap=s["policies"]["mujoco"],s["policies"]["sapien"]
    interpretation=(f'新 LoRA 在 MuJoCo 提前松手 {m["lora"]["reasons"].get("release",0)} 次，在 SAPIEN 提前松手 {sap["lora"]["reasons"].get("release",0)} 次。'
                    f'对应 IK 正控制为 {m["ik"]["success"]}/100 和 {sap["ik"]["success"]}/100。两种引擎使用不同接触求解和机械臂动力学；两者的差异无法只由学习策略解释。'
                    f'在 MuJoCo，绝对目标演员相对直接执行 LoRA 丢失 {s["pairs"]["mujoco"]["lora/rl"]["losses"]} 个原本成功的种子。局部增量演员有 {m["local-rl"]["reasons"].get("release",0)} 回合提前松手。')
    inference='Δ 及方括号为配对成功率差及保守 95% 区间（百分点），以转成、转败的精确二项区间经 Bonferroni 联合覆盖求差。转成和转败均按同一初态计数。p 为双侧精确 McNemar 检验，未作多重比较校正。结果覆盖已夹持插头的近孔阶段。'
    return locals()
def blocks():
    c=material()
    return [
        ("round2","第二轮 · 100 组配对插接",[c["headline"],c["scope"],c["perf"],("08-round2-paired.png","图 8　100 组初态的插接成功率与 Wilson 95% 区间。"),c["pairs"],c["inference"]]),
        ("r2diagnosis","第二轮 · 提前松手与对孔后超时",[c["diagnose"],c["diag"],c["rule"],("09-round2-failures.png","图 9　失败回合的夹爪命令与轴向深度。点标示双片几何对孔。"),c["cases"]]),
        ("r2cases","第二轮 · 双引擎失效分布",[c["interpretation"],c["dist"],("10-round2-replays.png","图 10　用记录命令重新运行 MuJoCo。每行依次显示初态和终态的主视角与腕部视角；终止原因及插深已逐步核验。"),"失败样例按机制选择首个符合条件的种子。完整各类失败数量见上表，包含符合成功标准的回合。"]),
        ("r2training","第二轮 · 阶段标注与成功示范回放",[c["phase"],c["phase_shift"],c["train"],"示范末端不足十步时以末命令补齐监督目标。TD3 以实际步数屏蔽终止后的奖励。真实录像按来源划分，物理引擎提供仿真成功标签。两组重新训练各使用一个模型随机种子。100 个配对初态衡量该检查点跨初态的表现，无法估计跨训练随机种子的方差。未执行四折真实录像交叉验证。各项改动同时引入，其单独贡献需要消融试验。","evidence/round2 保存逐步轨迹。字段依次为夹爪命令、执行后深度与径向误差、双片对孔、执行前深度与对孔标志、六轴命令。距离单位为米，关节角单位为弧度。"])]
def sections(table,figure):
    from html import escape
    out=[]
    for ident,title,items in blocks():
        out.append(f'<section id="{ident}"><h2>{title}</h2>')
        for item in items:
            if isinstance(item,str):out.append("<p>"+escape(item)+"</p>")
            elif isinstance(item,tuple):out.append(figure(*item))
            else:out.append(table(item[0],item[1:]))
        out.append("</section>")
    return "".join(out)
def markdown():
    out=[]
    for ident,title,items in blocks():
        out.append("## "+title)
        for v in items:
            if isinstance(v,str):out.append(v)
            elif isinstance(v,tuple):out.append(f"![{v[1]}](figures/{v[0]})")
            else:out.append("\n".join(["| "+" | ".join(map(str,r))+" |" for r in [v[0],["---"]*len(v[0]),*v[1:]]]))
    out.append("[逐步轨迹](evidence/round2/) · [模型](models/round2/) · [HTML](reports/aitachi-arms-training-report.html) · [PDF](reports/aitachi-arms-training-report.pdf)")
    return "\n\n".join(out)
def update_readme():
    path=D.parents[1]/"README.md"
    text=path.read_text(encoding="utf8")
    left="<!-- round2-start -->";right="<!-- round2-end -->"
    insert=left+"\n"+markdown()+"\n"+right
    if left in text and right in text:
        text=text.split(left,1)[0]+insert+text.split(right,1)[1]
    else:
        text=text.replace("## 实验结果",insert+"\n\n## 第一轮实验结果",1)
    path.write_text(text,encoding="utf8")
if __name__=="__main__":update_readme()

