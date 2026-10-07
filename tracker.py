import numpy as np
from collections import deque
import config


class Track:
    def __init__(self, track_id, center, width):
        self.id = track_id
        self.center = center
        self.width = width
        self.missed = 0
        self.votes = deque(maxlen=config.VOTE_WINDOW)

    def add_vote(self, is_unknown):
        self.votes.append(is_unknown)

    def is_confirmed_unknown(self):
        return sum(self.votes) >= config.VOTE_UNKNOWN_MIN


class FaceTracker:
    def __init__(self):
        self.tracks = []
        self.next_id = 1

    def update(self, faces):
        # 1. مركز وعرض كل وجه جديد
        detections = []
        for face in faces:
            x, y, w, h = face[:4]
            center = np.array([x + w / 2, y + h / 2])
            detections.append((center, w))

        # 2. كل الأزواج (وجه، مسار) القريبة كفاية
        pairs = []
        for d_idx, (center, width) in enumerate(detections):
            for t_idx, track in enumerate(self.tracks):
                dist = np.linalg.norm(center - track.center)
                if dist <= config.TRACK_MAX_DIST_RATIO * width:
                    pairs.append((dist, d_idx, t_idx))
        pairs.sort()

        # 3. الربط: الأقرب أول، وكل وجه ومسار مرة وحدة بس
        matched = {}
        used_tracks = set()
        for dist, d_idx, t_idx in pairs:
            if d_idx in matched or t_idx in used_tracks:
                continue
            matched[d_idx] = self.tracks[t_idx]
            used_tracks.add(t_idx)

        # 4. تحديث المسارات اللي انربطت
        for d_idx, track in matched.items():
            center, width = detections[d_idx]
            track.center = center
            track.width = width
            track.missed = 0

        # 5. المسارات اللي ما انربطت: زيدي الغياب
        for t_idx, track in enumerate(self.tracks):
            if t_idx not in used_tracks:
                track.missed += 1

        # 6. الوجوه اللي ما انربطت: مسار جديد
        for d_idx, (center, width) in enumerate(detections):
            if d_idx not in matched:
                track = Track(self.next_id, center, width)
                self.next_id += 1
                self.tracks.append(track)
                matched[d_idx] = track

        # 7. احذفي المسارات اللي غابت كتير
        self.tracks = [
            t for t in self.tracks if t.missed <= config.TRACK_MAX_MISSED
        ]

        # 8. رجعي لكل وجه مساره، بنفس ترتيب faces
        return [matched[i] for i in range(len(detections))]