import cv2
import numpy as np
import config
from face_engine import FaceEngine
from tracker import FaceTracker

tracker = FaceTracker()  # إنشاء كائن التتبع

# 1. تهيئة المحرك والكاميرا
engine = FaceEngine()
cap = cv2.VideoCapture(config.CAMERA_INDEX)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

# 2. تحميل قاعدة بيانات البصمات المسجلة من مجلد التسجيل (ENROLL_DIR)
known_faces = {}
enroll_dir = config.ENROLL_DIR

if enroll_dir.exists():
    for file_path in enroll_dir.glob("*.npy"):
        name = file_path.stem
        samples = np.load(file_path)
        known_faces[name] = samples
    print(f"Loaded known faces: {list(known_faces.keys())}")
else:
    print("Warning: Enrollment directory not found! No faces to recognize.")

# قوائم أداة القياس
mine_scores = []
others_scores = []

print("\n--- Measurement Tool Active ---")
print("Press 'm' while your face is visible to record your score.")
print("Press 'o' while an unregistered face is visible to record others' score.")
print("Press 'ESC' or 'q' to exit and view statistics.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame from camera.")
        break

    display_frame = frame.copy()
    faces = engine.detect(frame)

    # *** خطوة التتبع: تحديث المسارات بناءً على الوجوه الجديدة في هذا الفريم ***
    tracks = tracker.update(faces)

    current_best_similarity = 0.0

    # ربط كل وجه بمساره الخاص لتطبيق التصويت المستقر
    for face, track in zip(faces, tracks):
        current_embedding = engine.get_embedding(frame, face)
        
        best_match_name = "Unknown"
        highest_similarity = 0.0

        for name, samples in known_faces.items():
            for sample in samples:
                sample_reshaped = sample.reshape(1, -1)
                score = engine.similarity(current_embedding, sample_reshaped)
                if score > highest_similarity:
                    highest_similarity = score
                    best_match_name = name

        current_best_similarity = highest_similarity  # حفظ أعلى قيمة للفريم الحالي

        # تحديد هل الوجه الحالي غريب أم لا بناءً على العتبة
        is_unknown = (highest_similarity < config.MATCH_THRESHOLD)
        
        # *** إضافة التصويت لصندوق أصوات هذا المسار تحديداً ***
        track.add_vote(is_unknown)
        
        # التأكد من القرار النهائي عبر نظام التصويت لمنع الاهتزاز
        confirmed_unknown = track.is_confirmed_unknown()

        if not confirmed_unknown and highest_similarity >= config.MATCH_THRESHOLD:
            box_color = (0, 255, 0)  # أخضر
            label = f"ID:{track.id} {best_match_name} ({highest_similarity:.2f})"
        else:
            box_color = (0, 0, 255)  # أحمر
            label = f"ID:{track.id} Unknown ({highest_similarity:.2f})"

        x, y, w, h = face[:4].astype(int)
        cv2.rectangle(display_frame, (x, y), (x + w, y + h), box_color, 2)
        cv2.putText(display_frame, label, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

    # عرض معلومات أداة القياس على الشاشة
    info_text = f"Recorded -> Mine: {len(mine_scores)} | Others: {len(others_scores)}"
    cv2.putText(display_frame, info_text, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    cv2.imshow("Face Recognition - Measurement Tool", display_frame)

    # قراءة زر الكيبورد مرة واحدة فقط بكل دورة
    key = cv2.waitKey(1) & 0xFF

    if key == 27 or key == ord('q'):
        break

    # تسجيل قياساتك عند الضغط على 'm'
    elif key == ord('m'):
        if len(faces) == 1:
            mine_scores.append(current_best_similarity)
            print(f"[Recorded] Mine score: {current_best_similarity:.4f}")
        else:
            print("[Warning] Press 'm' only when exactly one face is visible!")

    # تسجيل قياسات الآخرين عند الضغط على 'o'
    elif key == ord('o'):
        if len(faces) == 1:
            others_scores.append(current_best_similarity)
            print(f"[Recorded] Others score: {current_best_similarity:.4f}")
        else:
            print("[Warning] Press 'o' only when exactly one face is visible!")

cap.release()
cv2.destroyAllWindows()

# طباعة النتائج والإحصائيات بعد الخروج
print("\n==================== MEASUREMENT RESULTS ====================")
if len(mine_scores) > 0:
    print(f"MINE SCORES ({len(mine_scores)} samples):")
    print(f"  - Min (أسوأ لقطة لكِ): {np.min(mine_scores):.4f}")
    print(f"  - Max (أحسن لقطة لكِ): {np.max(mine_scores):.4f}")
    print(f"  - Mean (المتوسط):       {np.mean(mine_scores):.4f}")
else:
    print("No scores recorded for 'mine'.")

print("-" * 60)

if len(others_scores) > 0:
    print(f"OTHERS SCORES ({len(others_scores)} samples):")
    print(f"  - Min (أقل تشابه للغرباء): {np.min(others_scores):.4f}")
    print(f"  - Max (أعلى تشابه للغرباء): {np.max(others_scores):.4f}")
    print(f"  - Mean (المتوسط):          {np.mean(others_scores):.4f}")
else:
    print("No scores recorded for 'others'.")
print("=============================================================")