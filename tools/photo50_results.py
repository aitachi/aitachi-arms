"""Validate paired rollouts, summarize outcomes, and compose the calibrated report section."""
import json
from pathlib import Path
from statistics import median
import numpy as np
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/"evidence/photo50"
NAMES={"prior":"第二轮 LoRA","lora":"50 条示范 LoRA","ppo":"LoRA + PPO","token":"LoRA + RL-token"}
def analyze():
    models={};effects={};raw={}
    for method in NAMES:
        rows=[json.loads(s) for s in (D/f"test-{method}.jsonl").read_text().splitlines()]
        lookup={r["seed"]:r for r in rows};raw[method]=lookup
        seeds=[*range(2000,2100),*range(9000,9100)]
        assert len(rows)==len(lookup)==200 and sorted(lookup)==seeds
        groups={}
        for cohort,start in [("regression",2000),("new",9000)]:
            g=[lookup[i] for i in range(start,start+100)]
            for r in g:
                base=raw["prior"][r["seed"]]
                np.testing.assert_allclose(base["initial"],r["initial"],rtol=0,atol=0)
                assert len(r["trace"])==r["steps"] and np.isfinite(np.array(r["trace"])).all()
            ok=sum(r["success"] for r in g);drop=sum(r["released"] for r in g)
            failures={"never_aligned":0,"lost_alignment":0,"depth_or_hold":0}
            for row in g:
                if row["success"] or row["released"]:continue
                fit=[t[2] for t in row["trace"]]
                failures["never_aligned" if not any(fit) else "lost_alignment" if not fit[-1] else "depth_or_hold"]+=1
            assert sum(failures.values())==100-ok-drop
            ci=binomtest(ok,100).proportion_ci(method="wilson")
            groups[cohort]=dict(success=ok,released=drop,timeout=100-ok-drop,timeout_causes=failures,median_depth_mm=round(median(r["trace"][-1][0]*1000 for r in g),2),ci=[round(ci.low*100,1),round(ci.high*100,1)])
        models[method]=groups
    for a,b in [("lora","prior"),("ppo","lora"),("token","lora"),("token","ppo")]:
        gain=sum(raw[a][i]["success"] and not raw[b][i]["success"] for i in range(9000,9100))
        loss=sum(raw[b][i]["success"] and not raw[a][i]["success"] for i in range(9000,9100))
        effects[a+"-"+b]=dict(gain=gain,loss=loss,delta_pp=gain-loss,p=binomtest(gain,gain+loss).pvalue if gain+loss else 1.)
    result=dict(scores=models,paired_new=effects)
    (D/"analysis.json").write_text(json.dumps(result,indent=2))
    return result

def lines():
    result=json.loads((D/"analysis.json").read_text())
    rows=[]
    for m,n in NAMES.items():
        a=result["scores"][m];r=a["new"]
        rows.append([n,str(a["regression"]["success"]),str(r["success"]),f'{r["ci"][0]}–{r["ci"][1]}',str(r["released"]),str(r["timeout"]),str(r["median_depth_mm"])])
    return rows

def section(table):
    heads=["策略","回归成功 /100","新集成功 /100","新集 95% 区间 (%)","松手","超时","末步深度中位数 (mm)"]
    result=json.loads((D/"analysis.json").read_text())
    changes="；".join(f'{NAMES[k.split("-")[0]]} 相对 {NAMES[k.split("-")[1]]} {v["delta_pp"]:+d} 个百分点（改善 {v["gain"]}、退步 {v["loss"]}，配对精确检验 p={v["p"]:.3g}）' for k,v in result["paired_new"].items())
    return '<section id="photo50"><h2>照片校准后 · 50 条 MuJoCo 示范</h2><p>目标取插排中排右侧的平行双孔。插排面板约 183 × 73 mm，充电器壳体约 70 × 52 × 28 mm。模型采用 12.7 mm 插片中心距、1.45 mm 假设片厚及 2.3 × 7.5 mm 有效孔口。直通孔近似未包含保护门、簧片和实测阻力。</p><p>对准并深入 6 mm 时无接触，横移 2 mm 或偏航 12° 时分别检测到 8、16 个接触点。从已持握近孔位置生成 50 条可重复回放的示范，共 269 帧，双视角、20 Hz。LeRobot 数据集已重新打开并逐条核验首末帧。</p><p>π0.5 rank-32 LoRA 从上一轮权重继续 300 步。两条分支独立使用同一 LoRA：PPO 用 128 个新回合更新策略，RL-token 用 50 条示范中的 150 个采样位置训练编码器与动作头。测试策略均使用冻结的最终权重。</p>'+table(heads,lines())+'<p>'+changes+'。</p><p>每个测试集有 100 个配对初态。深度沿孔内方向为正。成功要求保持抓握、双片对孔且 10–17 mm 深度连续保持三步。区间反映测试初态抽样的不确定性。每条训练分支仅运行一次。</p></section>'

if __name__=="__main__":analyze()

