"""MediaPipe face landmarker on sampled video frames, CPU delegate."""
from __future__ import annotations


def track_face(path: str, model: str, stride: int = 1, width: int = 640) -> tuple:
    """Per sampled frame: blendshape scores and the 4 x 4 face transform, NaN when no face is found."""
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision
    opt = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model), delegate=BaseOptions.Delegate.CPU),
                                       running_mode=vision.RunningMode.VIDEO, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    cap, rows, names, i = cv2.VideoCapture(str(path)), [], None, -1
    if not cap.isOpened():
        raise ValueError("video cannot be opened")
    fps = cap.get(cv2.CAP_PROP_FPS)
    with vision.FaceLandmarker.create_from_options(opt) as lm:
        while cap.grab():
            i += 1
            if i % stride:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(cv2.resize(frame, (width, round(h * width / w))), cv2.COLOR_BGR2RGB)
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / fps))
            if r.face_blendshapes:
                names = names or [b.category_name for b in r.face_blendshapes[0]]
                rows.append(np.r_[[b.score for b in r.face_blendshapes[0]], np.ravel(r.facial_transformation_matrixes[0])])
            else:
                rows.append(None)
    cap.release()
    if names is None:
        raise ValueError("no face found in the clip")
    return np.array([np.full(len(names) + 16, np.nan) if r is None else r for r in rows]), names
