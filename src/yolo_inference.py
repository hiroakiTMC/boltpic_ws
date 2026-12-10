"""
画像を入力して YOLO (Bounding Box) の推論を行い、
結果をターミナルに表示し、画像に描画して保存・表示するプログラム。

使い方:
    python yolo_inference.py --image test.jpg --model best.pt
    python yolo_inference.py --image test.jpg --model yolo11n.pt --conf 0.25 --output result.jpg
    python yolo_inference.py --image test.jpg --no-show      # 画面表示なし (SSH等)
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="YOLO Bounding Box inference")
    parser.add_argument("--image", required=True, help="入力画像のパス")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLOモデルのパス (例: best.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence閾値")
    parser.add_argument("--output", default="result.jpg", help="出力画像のパス")
    parser.add_argument("--no-show", action="store_true", help="ウィンドウ表示をしない")
    args = parser.parse_args()

    # 画像読み込み
    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"画像を読み込めません: {args.image}")

    # モデル読み込み
    model = YOLO(args.model)

    # 推論
    results = model.predict(source=image, conf=args.conf, verbose=False)
    result = results[0]

    # 検出結果を表示
    print(f"検出数: {len(result.boxes)}")
    for i, box in enumerate(result.boxes):
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        print(
            f"[{i}] Class: {result.names[cls_id]}, "
            f"Confidence: {conf:.3f}, "
            f"BBox(x1,y1,x2,y2): ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
        )

    # Bounding Box を描画
    annotated = result.plot()

    # 保存
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), annotated)
    print(f"Saved: {out_path}")

    # 表示
    if not args.no_show:
        cv2.imshow("YOLO Result", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
