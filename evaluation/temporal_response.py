"""Deterministic tracker and count filter experiment without camera or detector."""
from statistics import mean
from demo_lop_hoc import MIN_TRACK_HITS, PersonTracker, TemporalCountFilter


def simulate(counts, method, window, fps=10):
    tracker = PersonTracker()
    smoother = TemporalCountFilter(window)
    output = []
    for frame, count in enumerate(counts):
        detections = [((20 + 80*i, 20, 60 + 80*i, 60), .9) for i in range(count)]
        tracks = tracker.update(detections, frame / fps)
        confirmed = sum(t["detected"] and t["hits"] >= MIN_TRACK_HITS for t in tracks)
        output.append(smoother.estimate(count, confirmed, method))
    return output


def main():
    print("| Bộ lọc | 0→1 | 1→2 | 2→1 | 1→0 | Lỗi khi mất 1 frame | Lỗi khi mất 3 frame | MAE |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    truth = [n for n in (0, 1, 2, 1, 0) for _ in range(20)]
    observed = truth.copy()
    observed[31] = 0
    observed[70:73] = [0]*3
    for method, window in (("median", 1), ("median", 5), ("median", 7),
                           ("tracked", 5), ("tracked", 7)):
        output = simulate(observed, method, window)
        delays = [output[i:i+10].index(truth[i]) for i in (20, 40, 60, 80)]
        errors = [abs(a-b) for a, b in zip(output, truth)]
        values = delays + [sum(errors[31:40]), sum(errors[70:80]), mean(errors)]
        print(f"| {method} {window} | " + " | ".join(map(str, values)) + " |")


if __name__ == "__main__":
    main()
