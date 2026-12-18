"""Select analysis samples and decode natural-orientation JPEGs from the source."""

import math
from contextlib import closing

import cv2
from celery.exceptions import SoftTimeLimitExceeded

from app.schemas.coaching import KeyframeItem, KeyframesResponse
from app.services.s3_client import get_s3_client


def select_keyframes(indices, phases, impact_frame=None):
    """Choose phase exemplars, filling gaps by sampling the active window."""
    indices = sorted(set(indices))
    if not indices:
        return []
    selected = {}
    if impact_frame in indices:
        selected[impact_frame] = "impact_proxy"
    for name, bounds in phases.items():
        if not isinstance(bounds, (list, tuple)) or len(bounds) < 2:
            continue
        start, end = bounds[:2]
        if end < indices[0] or start > indices[-1]:
            continue
        label = "impact_proxy" if name in ("impact", "contact") else name
        if label in selected.values():
            continue
        target = (start + end) // 2
        index = min(indices, key=lambda i: abs(i - target))
        if start <= index <= end:
            selected.setdefault(index, label)
        if len(selected) == 6:
            break
    for n in (0, 5, 2, 4, 1, 3):
        if len(selected) >= 6:
            break
        index = indices[round(n * (len(indices) - 1) / 5)]
        selected.setdefault(index, "swing")
    return sorted(selected.items())


def _jpeg(cap, index):
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
        raise ValueError("seek failed")
    ok, frame = cap.read()
    if not ok:
        raise ValueError("read failed")
    height, width = frame.shape[:2]
    if width > 640:
        frame = cv2.resize(
            frame, (640, max(1, round(height * 640 / width))), interpolation=cv2.INTER_AREA
        )
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError("encode failed")
    return data.tobytes()


class KeyframeExtractor:
    def __init__(self, s3_client=None):
        self.s3 = s3_client

    def extract_and_upload(
        self,
        analysis_id,
        video_path,
        *,
        indices,
        phases,
        fps=None,
        source_indices=None,
        impact_frame=None,
    ):
        items = []
        images = []
        reason = "keyframe_extraction_failed"
        try:
            chosen = select_keyframes(indices, phases, impact_frame)
            if not chosen or not video_path:
                return {"status": "unavailable", "reason": "no_keyframes", "items": []}, []
            cap = cv2.VideoCapture(str(video_path))
            try:
                for i, label in chosen:
                    index = int(source_indices[i]) if source_indices is not None else i
                    if items and index <= items[-1]["frame_index"]:
                        continue
                    images.append(_jpeg(cap, index))
                    key_id = f"kf{len(images)}"
                    items.append(
                        dict(
                            keyframe_id=key_id,
                            label=label,
                            frame_index=index,
                            timestamp_sec=index / fps
                            if fps and math.isfinite(fps) and fps > 0
                            else None,
                            s3_key=f"analyses/{analysis_id}/keyframes/{key_id}_{index}.jpg",
                        )
                    )
            finally:
                cap.release()
            reason = "keyframe_upload_failed"
            s3 = self.s3 or get_s3_client()
            for item, image in zip(items, images, strict=True):
                s3._client.put_object(
                    Bucket=s3._bucket, Key=item["s3_key"], Body=image, ContentType="image/jpeg"
                )
            return {"status": "available", "reason": None, "items": items}, images
        except SoftTimeLimitExceeded:
            raise
        except Exception:
            return {"status": "unavailable", "reason": reason, "items": []}, []


def _checked_key(item, analysis_id):
    key = item["s3_key"]
    if analysis_id is not None and not key.startswith(f"analyses/{analysis_id}/keyframes/"):
        raise ValueError("invalid namespace")
    if ".." in key.split("/"):
        raise ValueError("invalid key")
    return key


def build_keyframes_response(keyframes_data, s3_client, analysis_id=None):
    if keyframes_data.get("status") != "available":
        return KeyframesResponse(status="unavailable", reason=keyframes_data.get("reason"))
    try:
        items = []
        for item in keyframes_data["items"]:
            url = s3_client.generate_presigned_download_url(
                _checked_key(item, analysis_id), expires_in=3600
            )
            items.append(
                KeyframeItem(
                    **{
                        k: item.get(k)
                        for k in ("keyframe_id", "label", "frame_index", "timestamp_sec")
                    },
                    image_url=url,
                )
            )
        return KeyframesResponse(status="available", items=items)
    except SoftTimeLimitExceeded:
        raise
    except Exception:
        return KeyframesResponse(status="unavailable", reason="keyframe_signing_failed")


def download_keyframes(data, analysis_id):
    if not data or data.get("status") != "available":
        return []
    try:
        client = get_s3_client()
        images = []
        for item in data["items"][:6]:
            obj = client._client.get_object(
                Bucket=client._bucket, Key=_checked_key(item, analysis_id)
            )
            with closing(obj["Body"]) as body:
                image = body.read(2_000_001)
                if not image or len(image) > 2_000_000:
                    return []
                images.append(image)
        return images
    except SoftTimeLimitExceeded:
        raise
    except Exception:
        return []
