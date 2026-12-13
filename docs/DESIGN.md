@'
# Design specification

Direction: modern, calm, high-contrast, professional. Dark navy by default, matching the project presentation. Arabic first (RTL), English second (LTR).

## Color tokens
- bg: #0B1220
- surface: #121B2F
- surface-2: #1A2540
- border: #26324F
- text: #E8EEF9
- muted: #9AA8C7
- success (check-in, recognized): #22C55E
- info (check-out, main accent): #38BDF8
- danger (not recognized, errors): #EF4444
- warning (flagged records): #F59E0B
Never use color alone: always add an icon and a text label. A light theme is optional later.

## Typography
- Arabic: Cairo. Latin: Inter. Monospace for numbers in tables if needed.
- Kiosk buttons 28 to 36 px. Admin body 14 to 16 px. Clear hierarchy: one title size, one section size.

## Language and direction
- Default Arabic with dir="rtl"; toggle to English with dir="ltr". Use logical CSS properties (margin-inline-start, padding-inline-end).
- Digits 0-9 everywhere. 24-hour time. All texts through react-i18next, no hardcoded strings.

## Kiosk (full screen, no sidebar)
1. Home: two very large buttons, "Check in" (green) and "Check out" (blue), plus the current time. Minimum touch target 64 px.
2. Scanning: centered camera preview with an oval face guide, a countdown ring (10 seconds), one short instruction line.
3. Confirmation: large card with the name and time, a Cancel button for 5 seconds, then return to home automatically.
4. Not recognized: calm red message and a "Try again" button. Nothing is saved.
5. Errors: camera permission denied, backend unreachable. Each has a clear message and a retry action.

## Admin dashboard
- Layout: sidebar (right in RTL), top bar with admin name and language toggle, content in cards.
- Pages: Login, Dashboard (present now, today's check-ins and check-outs, flagged count), Employees (table, add, deactivate, delete), Enrollment (camera, progress 0/15, pose hints), Attendance log (filters, CSV export), Daily summary, Corrections, Settings.
- Tables: sticky header, pagination, search. Badges: in = green, out = blue, flagged = amber.
- Every list has loading (skeleton), empty and error states.

## Components
Button (primary, secondary, danger), Card, Table, Modal, Toast, Badge, EmptyState, Skeleton, CameraView, LanguageToggle.

## Accessibility
Visible focus rings, contrast ratio of at least 4.5:1, aria-live announcements for kiosk results, keyboard access in the admin dashboard.

## Key texts
- Check in: تسجيل دخول
- Check out: تسجيل خروج
- Welcome: أهلاً {name}
- Not recognized: لم يتم التعرف عليك
- Cancel: إلغاء
- Try again: حاول مرة أخرى
'@ | Set-Content -Path docs\DESIGN.md -Encoding utf8
## Motion

The full motion specification is in docs/MOTION.md. Build Tier 1 first. Reference prototype: docs/motion/smart-eye.reference.html.
