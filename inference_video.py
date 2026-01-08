import torch
#################################### For Video ####################################
import numpy as np
import cv2
from sam3.model_builder import build_sam3_video_predictor

video_predictor = build_sam3_video_predictor()
video_path = "assets/videos/bedroom.mp4" # a JPEG folder or an MP4 video file
# Start a session
response = video_predictor.handle_request(
    request=dict(
        type="start_session",
        resource_path=video_path,
    )
)
response = video_predictor.handle_request(
    request=dict(
        type="add_prompt",
        session_id=response["session_id"],
        frame_index=0, # Arbitrary frame index
        text="children",
    )
)
output = response["outputs"]

#################################### Video Processing & Saving ####################################
# ここから下が、指定された仕様に合わせて追加した「動画保存用コード」です

print("動画全体の追跡(Propagate)を開始します...")

# 1. 最初のフレームの指示を、動画全体に伝播させる
propagate_response = video_predictor.handle_request(
    request=dict(
        type="propagate_in_video",
        session_id=response["session_id"],
    )
)

video_segments = propagate_response["outputs"]
print("追跡完了。動画の書き出し処理を開始します...")

# 2. 動画を読み込み、マスクを重ねて保存する
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"エラー: 動画ファイルが見つかりません: {video_path}")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# 保存設定
output_path = "output_video_tracked.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

frame_idx = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # そのフレームにマスク情報があるか確認
    if frame_idx in video_segments:
        masks = video_segments[frame_idx]["masks"]
        
        # マスクデータの整形（GPU→CPU, 次元削除）
        if hasattr(masks, 'cpu'):
            merged_mask = masks.sum(dim=0) > 0
            merged_mask = merged_mask.cpu().numpy()
        else:
            merged_mask = masks.sum(axis=0) > 0
            
        merged_mask = np.squeeze(merged_mask)

        # マスクがある場合、緑色で重ねる
        if np.any(merged_mask):
            # 緑色の画像を作成
            color_mask = np.zeros_like(frame)
            color_mask[:, :, 1] = 255 # Green
            
            # マスク部分を透過合成
            mask_bool = merged_mask.astype(bool)
            alpha = 0.5
            frame[mask_bool] = cv2.addWeighted(
                frame[mask_bool], 1 - alpha, 
                color_mask[mask_bool], alpha, 
                0
            )

    out.write(frame)
    
    if frame_idx % 30 == 0:
        print(f"Processing frame {frame_idx}/{total_frames}...")
        
    frame_idx += 1

cap.release()
out.release()
print(f"完了しました。保存先: {output_path}")