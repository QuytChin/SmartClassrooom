"""Compare two independent count-annotation passes on matching video frames."""
import argparse
import csv
from datetime import datetime, timedelta
from math import ceil
from pathlib import Path
import sys


DEFAULT_REGION = "0.0,0.0,1.0,1.0"


def read_pass(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if any((row.get("annotation_status") or "").strip().lower() == "incomplete" for row in rows):
        raise ValueError(f"Lượt gán nhãn chưa hoàn tất: {path}")

    frames = {}
    metadata = {key: set() for key in ("session_id", "split", "target", "region",
                                       "lighting", "distance", "occlusion", "posture")}
    for row in rows:
        raw_frame = (row.get("frame") or "").strip()
        if not raw_frame:  # The labeler writes one complete-session marker at EOF.
            continue
        frame = int(raw_frame)
        if frame < 1 or frame in frames:
            raise ValueError(f"Frame phải dương và duy nhất trong {path}.")
        row["frame"] = frame
        for key in metadata:
            value = (row.get(key) or "").strip()
            if key == "target" and not value:
                value = "heads"
            if key == "region" and not value:
                value = DEFAULT_REGION
            if value:
                metadata[key].add(value)
        raw_ambiguous = (row.get("ambiguous") or "").strip().lower()
        if raw_ambiguous not in ("", "false", "0", "true", "1"):
            raise ValueError(f"Cờ ambiguous không hợp lệ ở frame {frame} trong {path}.")
        ambiguous = raw_ambiguous in ("true", "1")
        if ambiguous:
            lo, hi = int(row["min_count"]), int(row["max_count"])
            if lo < 0 or hi <= lo:
                raise ValueError(f"Khoảng nhãn không hợp lệ ở frame {frame} trong {path}.")
            row["label"] = ("interval", lo, hi)
        else:
            count = int(row["count_gt"])
            if count < 0:
                raise ValueError(f"Count âm ở frame {frame} trong {path}.")
            row["label"] = ("point", count)
        frames[frame] = row

    if not frames:
        raise ValueError(f"Không có nhãn frame trong {path}.")
    for key, values in metadata.items():
        if len(values) > 1:
            raise ValueError(f"Một lượt trộn nhiều {key} trong {path}.")
    for key in ("session_id", "split"):
        if not metadata[key]:
            raise ValueError(f"Thiếu {key} trong {path}.")
    return frames, {key: next(iter(values), "") for key, values in metadata.items()}


def compare(first_path, second_path):
    if Path(first_path).resolve() == Path(second_path).resolve():
        raise ValueError("Cần hai file CSV riêng cho hai lượt gán nhãn.")
    first, meta_a = read_pass(first_path)
    second, meta_b = read_pass(second_path)
    for key in ("session_id", "split", "target", "region", "lighting", "distance",
                "occlusion", "posture"):
        if meta_a[key] and meta_b[key] and meta_a[key] != meta_b[key]:
            raise ValueError(f"Hai lượt gán nhãn khác {key}.")

    shared = sorted(first.keys() & second.keys())
    if not shared:
        raise ValueError("Hai lượt không có frame chung.")
    if second.keys() - first.keys():
        raise ValueError("Mọi frame gán lại phải có trong lượt gán nhãn đầu.")
    exact = errors = point_pairs = interval_pairs = 0
    one_interval = one_interval_covered = two_intervals = interval_overlap = 0
    for frame in shared:
        a, b = first[frame], second[frame]
        ta = (a.get("timestamp_seconds") or "").strip()
        tb = (b.get("timestamp_seconds") or "").strip()
        if ta and tb and abs(float(ta) - float(tb)) > .00051:
            raise ValueError(f"Timestamp khác nhau ở frame {frame}.")
        la, lb = a["label"], b["label"]
        if la[0] == lb[0] == "point":
            difference = abs(la[1] - lb[1])
            errors += difference
            exact += difference == 0
            point_pairs += 1
        else:
            interval_pairs += 1
            if la[0] == lb[0] == "interval":
                two_intervals += 1
                interval_overlap += max(la[1], lb[1]) <= min(la[2], lb[2])
            else:
                point, interval = (lb, la) if la[0] == "interval" else (la, lb)
                one_interval += 1
                one_interval_covered += interval[1] <= point[1] <= interval[2]

    return {
        "frames_first": len(first), "frames_second": len(second), "frames_shared": len(shared),
        "unmatched_first": len(first.keys() - second.keys()),
        "unmatched_second": len(second.keys() - first.keys()),
        "point_pairs": point_pairs,
        "exact_agreement_percent": 100 * exact / point_pairs if point_pairs else None,
        "mae_count_difference": errors / point_pairs if point_pairs else None,
        "signed_differences": {
            str(delta): sum(1 for frame in shared
                            if first[frame]["label"][0] == second[frame]["label"][0] == "point"
                            and second[frame]["label"][1] - first[frame]["label"][1] == delta)
            for delta in sorted({second[frame]["label"][1] - first[frame]["label"][1]
                                 for frame in shared
                                 if first[frame]["label"][0] == second[frame]["label"][0] == "point"})
        },
        "mean_signed_difference": (
            sum(second[frame]["label"][1] - first[frame]["label"][1] for frame in shared
                if first[frame]["label"][0] == second[frame]["label"][0] == "point") / point_pairs
            if point_pairs else None
        ),
        "interval_pairs": interval_pairs,
        "one_interval_pairs": one_interval,
        "one_interval_covered_percent": 100 * one_interval_covered / one_interval if one_interval else None,
        "two_interval_pairs": two_intervals,
        "two_interval_overlap_percent": 100 * interval_overlap / two_intervals if two_intervals else None,
        "target": meta_a["target"] or meta_b["target"] or "heads",
        "session_id": meta_a["session_id"] or meta_b["session_id"] or "not recorded",
    }


def to_markdown(result, first_name, second_name):
    exact = "—" if result["exact_agreement_percent"] is None else f"{result['exact_agreement_percent']:.2f}%"
    mae = "—" if result["mae_count_difference"] is None else f"{result['mae_count_difference']:.3f}"
    one = "—" if result["one_interval_covered_percent"] is None else f"{result['one_interval_covered_percent']:.2f}%"
    two = "—" if result["two_interval_overlap_percent"] is None else f"{result['two_interval_overlap_percent']:.2f}%"
    return "\n".join([
        "# Độ nhất quán giữa hai lượt gán nhãn", "",
        f"- Mẫu: `{result['session_id']}`; target: `{result['target']}`.",
        f"- Lượt 1: `{first_name}` ({result['frames_first']} frame); lượt 2: `{second_name}` ({result['frames_second']} frame).",
        f"- Frame chung: {result['frames_shared']}; chỉ có ở lượt 1: {result['unmatched_first']}; chỉ có ở lượt 2: {result['unmatched_second']}.",
        "", "| Nhóm frame chung | Số frame | Chỉ số |",
        "|---|---:|---:|",
        f"| Cả hai đều là count rõ | {result['point_pairs']} | exact agreement {exact}; MAE giữa hai lượt {mae} count/frame |",
        f"| Có một khoảng mơ hồ | {result['one_interval_pairs']} | count rõ nằm trong khoảng {one} |",
        f"| Cả hai là khoảng mơ hồ | {result['two_interval_pairs']} | khoảng giao nhau {two} |",
        f"| Tổng có ít nhất một nhãn mơ hồ | {result['interval_pairs']} | không đưa vào MAE hoặc exact agreement |",
        f"| Chênh lệch có dấu (lượt 2 − lượt 1) | {result['point_pairs']} | mean {result['mean_signed_difference'] if result['mean_signed_difference'] is not None else '—'}; phân bố `{result['signed_differences']}` |",
        "", "MAE/exact chỉ tính trên frame mà cả hai lượt đều có một count rõ. Tỷ lệ khoảng cho biết mức tương thích của nhãn mơ hồ, không phải độ chính xác của detector.",
        "Nếu cùng người gán nhãn thực hiện lại sau ít nhất 24 giờ, đây là intra-rater agreement; nó không thay thế reviewer độc lập hoặc ground truth lớp học.", "",
    ])


def validate_reannotation(first_count, second_count, first_time, second_time):
    def parse(value):
        try:
            result = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("Thời điểm phải ở định dạng ISO 8601, ví dụ 2026-12-20T10:00:00+07:00.") from exc
        if result.tzinfo is None or result.utcoffset() is None:
            raise ValueError("Thời điểm phải kèm timezone UTC offset.")
        return result

    earlier, later = parse(first_time), parse(second_time)
    if later - earlier < timedelta(hours=24):
        raise ValueError("Hai lượt gán nhãn phải cách nhau ít nhất 24 giờ.")
    required = ceil(first_count * .20)
    if second_count < required:
        raise ValueError(f"Lượt gán lại có {second_count} frame; cần ít nhất {required} (20% của {first_count}).")
    return required


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="CSV lượt gán nhãn thứ nhất")
    parser.add_argument("second", type=Path, help="CSV lượt gán nhãn thứ hai")
    parser.add_argument("--markdown", type=Path, required=True, help="Đường dẫn file báo cáo Markdown mới")
    parser.add_argument("--first-time", required=True, help="Thời điểm lượt đầu theo ISO 8601 có timezone")
    parser.add_argument("--second-time", required=True, help="Thời điểm lượt gán lại theo ISO 8601 có timezone")
    args = parser.parse_args()
    try:
        result = compare(args.first, args.second)
        required = validate_reannotation(result["frames_first"], result["frames_second"],
                                         args.first_time, args.second_time)
        result["minimum_reannotation_frames"] = required
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        report = to_markdown(result, args.first.name, args.second.name)
        report += (f"Lượt gán lại đạt mức tối thiểu 20%: {result['frames_second']}/"
                   f"{result['frames_first']} frame (yêu cầu {required}), cách lượt đầu ít nhất 24 giờ.\n")
        with args.markdown.open("x", encoding="utf-8") as stream:
            stream.write(report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Đã ghi báo cáo: {args.markdown}")


if __name__ == "__main__":
    main()
