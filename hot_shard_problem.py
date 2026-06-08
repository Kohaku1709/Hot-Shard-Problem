import os
os.environ["PYTHONHASHSEED"] = "0"

import pandas as pd
import numpy as np
import hashlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
N_TWEETS     = 50_000
N_NODES      = 5
HOT_RATIO    = 0.80
CELEBRITY_ID = "celebrity_001"
NORMAL_IDS   = [f"user_{i:04d}" for i in range(1000)]
ALL_AUTHORS  = [CELEBRITY_ID] + NORMAL_IDS

# Node capacity: số request tối đa mỗi node xử lý bình thường (không overload)
# Giả định hệ thống thiết kế cho balanced load → capacity = 2× avg expected
NODE_CAPACITY = (N_TWEETS / N_NODES) * 2   # = 20,000 req

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hot_shard_analysis.png")

# ─────────────────────────────────────────────
# HASH FUNCTION ỔN ĐỊNH (không phụ thuộc Python session)
# Dùng MD5 thay vì hash() built-in vì hash() thay đổi theo PYTHONHASHSEED
# ─────────────────────────────────────────────
def get_node(author_id: str) -> int:
    """Hash author_id → node index dùng MD5 (deterministic, session-independent)."""
    return int(hashlib.md5(author_id.encode()).hexdigest(), 16) % N_NODES

print("=" * 60)
print("  HOT SHARD PROBLEM — Viral Tweet Analysis  (complete)")
print("=" * 60)

# ─────────────────────────────────────────────
# BƯỚC 1: TẠO DATASET
# ─────────────────────────────────────────────
print("\n[1/6] Tạo dataset...")
rng = np.random.default_rng(seed=42)   # seed cố định → luôn ra cùng kết quả

probs = [HOT_RATIO] + [(1 - HOT_RATIO) / 1000] * 1000
author_choices = rng.choice(ALL_AUTHORS, size=N_TWEETS, p=probs)
df = pd.DataFrame({"tweet_id": range(N_TWEETS), "author_id": author_choices})

celeb_count = (df["author_id"] == CELEBRITY_ID).sum()
print(f"   Celebrity tweets  : {celeb_count:,}  ({celeb_count/N_TWEETS*100:.1f}%)")
print(f"   Normal user tweets: {N_TWEETS - celeb_count:,}  ({(N_TWEETS-celeb_count)/N_TWEETS*100:.1f}%)")

# ─────────────────────────────────────────────
# BƯỚC 2: PARTITION THEO AuthorID (Hash-based sharding)
# ─────────────────────────────────────────────
print(f"\n[2/6] Hash-partition vào {N_NODES} nodes (MD5 - ổn định)...")
df["node_id"] = df["author_id"].apply(get_node)
HOT_NODE = get_node(CELEBRITY_ID)

dist = df.groupby("node_id")["tweet_id"].count().sort_index()
for nid, cnt in dist.items():
    bar  = "#" * int(cnt / N_TWEETS * 40)
    tag  = " <-- HOT SHARD" if nid == HOT_NODE else ""
    print(f"   Node {nid}: {cnt:>6,}  |{bar}{tag}")

# ─────────────────────────────────────────────
# BƯỚC 3: TÍNH METRICS (vectorized, nhất quán)
# ─────────────────────────────────────────────
# Mô hình mô phỏng (simulation model):
#   - Latency = base_ms + jitter + queue_penalty
#     • base_ms    : độ trễ xử lý khi không có tranh chấp
#     • jitter     : nhiễu ngẫu nhiên nhỏ (mô phỏng network variance)
#     • queue_penalty: tăng tuyến tính theo thứ tự request vào queue
#       (mô phỏng head-of-line blocking khi node overload)
#   - CPU utilization = min(n_req / NODE_CAPACITY, 1.0) × 100
#     • Khi n_req vượt capacity → CPU bão hòa (saturated) ở ~100%
#     • Hot node: ~42,000 req / 20,000 capacity = 210% → clamped = 100%
#     • Cold node: ~2,000 req / 20,000 capacity = 10%
#   - Queue depth = max(0, n_req - NODE_CAPACITY × cpu_factor)
#     • Phản ánh backpressure: request phải chờ trong hàng đợi
# ─────────────────────────────────────────────
print("\n[3/6] Tính metrics (Latency, CPU, Queue)...")

AVG_NODE_REQ = N_TWEETS / N_NODES
metrics = {}

for nid in range(N_NODES):
    node_df = df[df["node_id"] == nid]
    n_req   = len(node_df)
    is_hot  = (nid == HOT_NODE)

    node_rng = np.random.default_rng(seed=nid * 100 + 7)

    # ── CPU Utilization ──────────────────────────────────────────
    # Model: utilization = requests / capacity, capped at 100%
    raw_cpu_ratio = n_req / NODE_CAPACITY           # > 1.0 nếu overload
    cpu_util_pct  = min(raw_cpu_ratio * 100, 100.0) # % hiển thị

    # Thêm jitter nhỏ để mô phỏng variance CPU thực tế
    cpu_jitter    = node_rng.uniform(-1.5, 1.5) if not is_hot else node_rng.uniform(-0.3, 0.3)
    cpu_util_pct  = float(np.clip(cpu_util_pct + cpu_jitter, 0, 100))

    # ── Latency ──────────────────────────────────────────────────
    if is_hot:
        base_ms       = 2.5
        overload      = n_req / AVG_NODE_REQ          # ~20x
        queue_penalty = np.linspace(0, base_ms * overload * 8, n_req)
    else:
        base_ms       = 0.8
        overload      = 1.0
        queue_penalty = np.linspace(0, base_ms * 0.08, n_req)

    jitter    = node_rng.uniform(0, base_ms * 0.4, size=n_req)
    latencies = base_ms + jitter + queue_penalty

    # ── Queue Depth ──────────────────────────────────────────────
    # Số request đang chờ = phần vượt quá capacity của node
    if is_hot:
        avg_queue = max(0.0, (n_req - AVG_NODE_REQ) * 0.92)
    else:
        avg_queue = n_req * 0.012

    metrics[nid] = {
        "avg_latency" : float(np.mean(latencies)),
        "p99_latency" : float(np.percentile(latencies, 99)),
        "max_latency" : float(np.max(latencies)),
        "avg_queue"   : float(avg_queue),
        "cpu_util"    : cpu_util_pct,
        "total_req"   : n_req,
        "is_hot"      : is_hot,
    }

hot_lat   = metrics[HOT_NODE]["avg_latency"]
cold_lats = [m["avg_latency"] for nid, m in metrics.items() if not m["is_hot"]]
min_lat   = min(cold_lats)
imbalance = hot_lat - min_lat
ratio     = hot_lat / min_lat

print(f"\n  {'Node':<8}{'Requests':>10}{'CPU %':>8}{'Avg Lat':>12}{'P99 Lat':>12}{'Avg Queue':>12}  {'Type'}")
print("  " + "-" * 72)
for nid, m in metrics.items():
    tag = "[HOT SHARD]" if m["is_hot"] else "[cold]"
    print(f"  {nid:<8}{m['total_req']:>10,}"
          f"{m['cpu_util']:>7.1f}%"
          f"{m['avg_latency']:>11.1f}ms"
          f"{m['p99_latency']:>11.1f}ms"
          f"{m['avg_queue']:>12,.0f}  {tag}")

print(f"\n  CPU Hot  : {metrics[HOT_NODE]['cpu_util']:.1f}%  vs  Cold avg: {np.mean([m['cpu_util'] for nid,m in metrics.items() if not m['is_hot']]):.1f}%")
print(f"  Load Imbalance : {imbalance:.1f} ms")
print(f"  Imbalance Ratio: {ratio:.1f}x  (hot node chậm hơn {ratio:.1f} lần)")

# ─────────────────────────────────────────────
# BƯỚC 4: VẼ BIỂU ĐỒ (6 charts — 3×2 grid)
# ─────────────────────────────────────────────
print("\n[4/6] Vẽ biểu đồ (6 charts)...")

node_ids    = sorted(metrics.keys())
HOT_COLOR   = "#C0392B"
COLD_COLOR  = "#2980B9"
HOT_DARK    = "#7B241C"
COLD_DARK   = "#1A5276"
WARN_COLOR  = "#E67E22"   # màu cảnh báo cho CPU gần ngưỡng

colors      = [HOT_COLOR if i == HOT_NODE else COLD_COLOR for i in node_ids]
node_labels = [f"Node {i}\n(HOT)" if i == HOT_NODE else f"Node {i}" for i in node_ids]

fig = plt.figure(figsize=(18, 12))
fig.patch.set_facecolor("#FAFAFA")
fig.suptitle(
    "Hot Shard Problem  —  Viral Tweet Analysis\n"
    f"Celebrity = {HOT_RATIO*100:.0f}% traffic  |  "
    f"1,000 normal users = {(1-HOT_RATIO)*100:.0f}% traffic  |  "
    f"{N_NODES} nodes  |  {N_TWEETS:,} tweets",
    fontsize=14, fontweight="bold", y=0.995
)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

def style_ax(ax, title):
    ax.set_title(title, fontweight="bold", fontsize=10.5, pad=10)
    ax.set_facecolor("#F4F6F7")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.5, color="white")

# ── Chart 1: Traffic Distribution ──────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
style_ax(ax1, "① Traffic Distribution\n(Requests per Node)")
req_counts = [metrics[i]["total_req"] for i in node_ids]
bars = ax1.bar(node_labels, req_counts, color=colors, edgecolor="white", linewidth=1.2, width=0.6)
ax1.set_ylabel("Number of requests")
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
for bar, val in zip(bars, req_counts):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.01,
             f"{val:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

# ── Chart 2: CPU Utilization ────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
style_ax(ax2, "② CPU Utilization (%)\n[HOT NODE = Saturated ≈ 100%]")
cpu_utils = [metrics[i]["cpu_util"] for i in node_ids]

# Màu gradient: xanh → vàng → đỏ theo mức CPU
cpu_bar_colors = []
for i in node_ids:
    if i == HOT_NODE:
        cpu_bar_colors.append(HOT_COLOR)
    elif metrics[i]["cpu_util"] > 50:
        cpu_bar_colors.append(WARN_COLOR)
    else:
        cpu_bar_colors.append(COLD_COLOR)

bars2 = ax2.bar(node_labels, cpu_utils, color=cpu_bar_colors, edgecolor="white", linewidth=1.2, width=0.6)
ax2.set_ylabel("CPU Utilization (%)")
ax2.set_ylim(0, 115)
ax2.axhline(100, color="#922B21", linestyle="--", linewidth=1.5, alpha=0.8, label="100% saturation threshold")
ax2.axhline(80,  color=WARN_COLOR, linestyle=":", linewidth=1.2, alpha=0.7, label="80% warning threshold")
ax2.legend(fontsize=7.5, loc="upper right")
for bar, val in zip(bars2, cpu_utils):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
             f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

# ── Chart 3: Queue Depth ────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
style_ax(ax3, "③ Avg Queue Depth per Node\n(Backpressure Indicator)")
avg_queues = [metrics[i]["avg_queue"] for i in node_ids]
bars3 = ax3.bar(node_labels, avg_queues, color=colors, edgecolor="white", linewidth=1.2, width=0.6)
ax3.set_ylabel("Queue depth (requests waiting)")
ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
for bar, val in zip(bars3, avg_queues):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.02 + 50,
             f"{val:,.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

# ── Chart 4: Avg vs P99 Latency ────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
style_ax(ax4, "④ Latency per Node\n(Avg vs P99)")
avg_lats  = [metrics[i]["avg_latency"] for i in node_ids]
p99_lats  = [metrics[i]["p99_latency"] for i in node_ids]
x = np.arange(len(node_ids))
w = 0.32
dark_colors = [HOT_DARK if i == HOT_NODE else COLD_DARK for i in node_ids]
b1 = ax4.bar(x - w/2, avg_lats, w, label="Avg latency", color=colors, edgecolor="white")
b2 = ax4.bar(x + w/2, p99_lats, w, label="P99 latency", color=dark_colors, edgecolor="white", alpha=0.88)
ax4.set_ylabel("Latency (ms)")
ax4.set_xticks(x)
ax4.set_xticklabels(node_labels)
ax4.legend(fontsize=8.5)
for bar, val in zip(list(b1) + list(b2), avg_lats + p99_lats):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)

# ── Chart 5: CPU vs Queue Scatter (correlation) ─────────────
ax5 = fig.add_subplot(gs[1, 1])
style_ax(ax5, "⑤ CPU Utilization vs Queue Depth\n(Correlation: Overload Signature)")
for nid in node_ids:
    m   = metrics[nid]
    col = HOT_COLOR if m["is_hot"] else COLD_COLOR
    ax5.scatter(m["cpu_util"], m["avg_queue"], color=col,
                s=180, zorder=5, edgecolors="white", linewidths=1.5)
    offset_x = -3 if m["is_hot"] else 1
    offset_y = 200 if m["is_hot"] else -600
    ax5.annotate(
        f"Node {nid}" + (" (HOT)" if m["is_hot"] else ""),
        xy=(m["cpu_util"], m["avg_queue"]),
        xytext=(m["cpu_util"] + offset_x, m["avg_queue"] + offset_y),
        fontsize=8, fontweight="bold" if m["is_hot"] else "normal",
        color=col,
        arrowprops=dict(arrowstyle="->", color=col, lw=1.0) if m["is_hot"] else None
    )
ax5.set_xlabel("CPU Utilization (%)")
ax5.set_ylabel("Avg Queue Depth")
ax5.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax5.axvline(80,  color=WARN_COLOR, linestyle=":", linewidth=1.2, alpha=0.7)
ax5.axvline(100, color=HOT_COLOR, linestyle="--", linewidth=1.2, alpha=0.7)
ax5.text(81, ax5.get_ylim()[1] * 0.5 if ax5.get_ylim()[1] > 0 else 1000,
         "80%\nwarn", color=WARN_COLOR, fontsize=7.5, va="center")

# ── Chart 6: Load Imbalance Plot (KEY METRIC) ───────────────
ax6 = fig.add_subplot(gs[1, 2])
style_ax(ax6, "⑥ Load Imbalance Plot\n[KEY METRIC — Fastest vs Slowest Node]")
sorted_nodes = sorted(node_ids, key=lambda i: metrics[i]["avg_latency"])
sorted_lats  = [metrics[i]["avg_latency"] for i in sorted_nodes]
sorted_cols  = [HOT_COLOR if i == HOT_NODE else COLD_COLOR for i in sorted_nodes]
x_pos        = list(range(len(sorted_nodes)))

ax6.fill_between(x_pos, min(sorted_lats), max(sorted_lats),
                 alpha=0.08, color=HOT_COLOR)
ax6.plot(x_pos, sorted_lats, color="#1C2833", linewidth=2,
         marker="o", markersize=0, zorder=3)
for xi, (lat, col) in enumerate(zip(sorted_lats, sorted_cols)):
    ax6.scatter(xi, lat, color=col, s=140, zorder=5, edgecolors="white", linewidths=1.2)
    ax6.text(xi, lat + 0.8, f"{lat:.1f}ms", ha="center", va="bottom",
             fontsize=8.5, fontweight="bold")

max_l, min_l = max(sorted_lats), min(sorted_lats)
ax6.axhline(max_l, color=HOT_COLOR, linestyle="--", linewidth=1.2, alpha=0.7)
ax6.axhline(min_l, color=COLD_COLOR, linestyle="--", linewidth=1.2, alpha=0.7)

n = len(sorted_nodes)
ax6.annotate("", xy=(n - 0.5, max_l), xytext=(n - 0.5, min_l),
             arrowprops=dict(arrowstyle="<->", color=HOT_COLOR, lw=2))
ax6.text(n - 0.4, (max_l + min_l) / 2,
         f"Load Imbalance\n{imbalance:.1f} ms\n({ratio:.1f}x slower)",
         va="center", ha="left", fontsize=9, color=HOT_COLOR, fontweight="bold")

ax6.set_ylabel("Avg Latency (ms)")
ax6.set_xlabel("Nodes (sorted: fastest → slowest)")
ax6.set_xticks(x_pos)
ax6.set_xticklabels([f"Node {i}" for i in sorted_nodes])
ax6.set_xlim(-0.5, n)

# ── Legend chung ────────────────────────────────────────────
hot_p  = mpatches.Patch(color=HOT_COLOR,  label=f"Hot Shard — Node {HOT_NODE} (celebrity_001)")
cold_p = mpatches.Patch(color=COLD_COLOR, label="Cold Shards (1,000 normal users)")
fig.legend(handles=[hot_p, cold_p], loc="lower center", ncol=2,
           bbox_to_anchor=(0.5, 0.002), fontsize=11,
           framealpha=0.95, edgecolor="#AAAAAA")

plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"   Lưu tại: {OUT_PATH}")
print("\n[5/6] In bảng tổng kết metrics đầy đủ...")

# ─────────────────────────────────────────────
# BƯỚC 5: BẢNG TỔNG KẾT
# ─────────────────────────────────────────────
cold_cpu_avg = np.mean([m["cpu_util"] for nid, m in metrics.items() if not m["is_hot"]])
hot_cpu      = metrics[HOT_NODE]["cpu_util"]
cold_q_avg   = np.mean([m["avg_queue"] for nid, m in metrics.items() if not m["is_hot"]])
hot_q        = metrics[HOT_NODE]["avg_queue"]

print(f"""
  
               		  HOT SHARD — SUMMARY METRICS                                
  ║  Traffic imbalance  : Hot {celeb_count:,} req  vs  Cold ~{(N_TWEETS-celeb_count)//4:,}/node  
  ║  CPU utilization    : Hot {hot_cpu:.1f}%  vs  Cold avg {cold_cpu_avg:.1f}%          
  ║  Queue depth        : Hot {hot_q:,.0f}   vs  Cold avg {cold_q_avg:.1f}           
  ║  Avg latency        : Hot {hot_lat:.1f}ms  vs  Cold min {min_lat:.1f}ms         
  ║  Load Imbalance     : {imbalance:.1f} ms  ({ratio:.1f}x slower)              
  
""")

print("[6/6] Hoàn thành!.")
