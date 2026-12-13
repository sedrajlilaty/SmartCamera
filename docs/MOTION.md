# Motion specification

Part of the design spec (docs/DESIGN.md). Reference prototype for the logo: docs/motion/smart-eye.reference.html (open it in a browser and reproduce its behavior as a React component).

## Principles
- Motion shows system state. No decoration without meaning.
- Animate only transform, opacity and SVG stroke-dashoffset. Never animate blur, shadows or layout properties.
- Use duration and easing tokens only: --dur-fast 150ms, --dur-base 250ms, --dur-slow 500ms, --dur-eye 550ms, --ease-out cubic-bezier(0.2, 0.8, 0.2, 1), --ease-eye cubic-bezier(0.7, 0, 0.2, 1).
- One attention-grabbing animation at a time per screen.
- prefers-reduced-motion: reduce -> remove all looping and decorative motion; state changes become instant or a fade of 100ms or less.
- Never flash more than 3 times per second. Never convey status by motion or color alone: always icon plus text.
- RTL: slides enter from the inline-start side, charts draw from right to left.
- Target 60fps on the kiosk machine. Pause every ambient animation when document.hidden is true and clean up on unmount.
- Tools: CSS and SVG for most items, Framer Motion (motion) for layout and shared-element transitions. GSAP and Lottie only if an item cannot be done otherwise.
- If an animation needs face geometry (box, 5 landmarks), the recognition endpoint may return it normalized (0 to 1). Never return pixels, frames or embeddings.

## Tiers (build in this order)
- Tier 1: A1, A4, B1, B3, B5, C1, D1
- Tier 2: A2, B2, B4, C2, C3, C4, C5, D2, D3, D4, D5, D6
- Tier 3: A3, A5, E1, E2

## A. Smart eye logo
Component SmartEye with prop state: idle | scanning | recognized | unknown. SVG: almond outline, sclera, iris, pupil, highlight, two curved eyelids clipped to the almond, a seam line, and a ring around the eye.

States:
- idle: lids closed, seam visible, iris muted (#9AA8C7), no ring.
- scanning: lids open (--dur-eye, --ease-eye), iris info (#38BDF8), dashed ring rotating 3s linear infinite, gaze sweeps +-12px over 1.6s alternate.
- recognized: lids open, iris success (#22C55E), solid ring, pupil scale 1.35.
- unknown: lids half-open (squint), iris danger (#EF4444), dashed ring rotating 1s, pupil scale 0.6.

Placement: app header (28px) mirrors the kiosk state; large on kiosk home; splash.
Accessibility: role="img" with an aria-label that names the state; results are announced by a separate aria-live region.

- A1 Status indicator (Tier 1): the states above, driven by the recognition session state.
- A2 Splash (Tier 2): first load per session only. The eye opens over 900ms while the pupil scales 0.4 to 1 (focus), then fades into home in 250ms.
- A3 Gaze follows pointer (Tier 3): large home logo only. The eye opens about 20% while the pointer or touch is near; the pupil follows within +-14px horizontally and +-8px vertically with smoothing.
- A4 Blink (Tier 1): while open, blink every 4 to 5 seconds (random jitter of 0.8s): close in 120ms, open in 200ms. Never blink during a state transition.
- A5 Breathing (Tier 3): the idle closed eye scales 1 to 1.03 over 4s ease-in-out infinite; seam opacity 0.6 to 1.

## B. Kiosk scanning
- B1 Countdown ring (Tier 1): an SVG circle around the face guide; stroke-dashoffset goes from 0 to full over 10s linear; the last 3 seconds shift the color from info to warning; it stops when a face is confirmed.
- B2 Scan line (Tier 2): a 2px line at 40% opacity travels top to bottom of the oval guide in 2.4s ease-in-out, alternate, infinite; hidden once a face is detected.
- B3 Corner brackets (Tier 1): four L-shaped brackets around each detected face (max 3 tracked IDs). They follow the face box with exponential smoothing (lerp factor 0.35 per frame) instead of jumping, and scale in from 1.15 to 1 over 150ms on appearance. Color: info while voting, success when confirmed, danger when unknown.
- B4 Landmarks (Tier 2): the 5 landmark dots appear one by one (60ms stagger, scale 0 to 1) and fade out after 600ms; only for the candidate being confirmed. Skip if geometry is not provided.
- B5 Vote bar (Tier 1): a row of segments equal to ATTENDANCE_VOTE_WINDOW. Each frame result fills the next segment from the inline-start side: success if it matches the leading candidate, muted otherwise. On confirmation all segments pulse once (scale 1 to 1.08 to 1, 250ms). The name is shown only after confirmation.

## C. Confirmation and results
- C1 Success check (Tier 1): the ring closes (stroke draw 400ms), the checkmark draws (300ms), then the name fades up (250ms, translateY 8px to 0).
- C2 Cancel bar (Tier 2): a bar under the card shrinks from full to empty over 5s linear; pressing Cancel stops it and fades the card out.
- C3 Unknown shake (Tier 2): the card shakes once (translateX +-8px, 3 cycles, 360ms total). No full-screen red flash.
- C4 Button ripple (Tier 2): on Check in / Check out press, a circular ripple expands from the touch point (scale 0 to 1 over 450ms, opacity 0.35 to 0), tinted by the button color.
- C5 Shared transition (Tier 2): the pressed button expands into the camera frame (shared layout, 350ms --ease-out) and reverses on return home.

## D. Admin dashboard
- D1 Count-up (Tier 1): dashboard numbers count from 0 to the value over 800ms ease-out on first mount only, with tabular numerals. Data refreshes animate only the difference.
- D2 Live feed (Tier 2): new attendance rows slide in from the top (translateY -12px to 0 plus fade, 250ms) with a success-tinted highlight that fades over 1.5s.
- D3 Charts (Tier 2): lines draw along their path in 700ms (right to left in RTL); bars grow from the baseline in 400ms with a 40ms stagger.
- D4 Skeleton shimmer (Tier 2): a subtle 1.4s loop; content replaces it with a 150ms fade.
- D5 Enrollment ring (Tier 2): a ring of 15 ticks around the camera; each captured sample fills one tick (150ms). A pose hint arrow (turn left, right, up, down, neutral) cross-fades between steps; a success pulse at 15 of 15.
- D6 Row collapse (Tier 2): deleted rows fade out then collapse their height over 250ms.

## E. Ambient and feedback
- E1 Dot grid (Tier 3): a very low-contrast dot grid (opacity 0.06 or less) drifting on a 60s linear loop. Disabled under reduced motion and when the page is hidden.
- E2 Sound (Tier 3): opt-in, default OFF, with a mute toggle remembered per device. Tones under 500ms: success (two rising notes), error (one low note). Never play before the first user gesture.

## Acceptance
- Every duration and easing comes from the tokens above.
- Reduced motion is verified with the browser's emulation; no layout shift is caused by animations; animations are cleaned up on unmount.
- A dev-only route /dev/motion lists every animation with controls to trigger each state.