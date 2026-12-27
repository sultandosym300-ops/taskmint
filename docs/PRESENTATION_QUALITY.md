# Presentation quality correction

The user explicitly retained the existing presentation design. Layout, wording, object dimensions, materials, colors and animation choreography are preserved.

- The old canvas ratio was capped at 1 on phones and 1.65 elsewhere, and antialiasing was disabled on high-density screens. The hero additionally enlarged this raster by CSS scale 1.38.
- Canvas dimensions now include physical device pixels and the existing CSS scale, with antialiasing enabled. A ratio ceiling of 3 and 8-million-pixel framebuffer ceiling bound graphics memory and fill cost. Resize updates the projection and framebuffer together.
- Rounded geometry uses additional subdivisions; the physical shape and size are unchanged.
- The original 1920×1080 MP4 is preferred over the compressed 1280×720 WebM. Loading remains visibility-controlled and playback controls/reduced-motion behavior remain intact. This is original Full HD, not an upscaled 4K claim.
- Transparent fallback posters are rendered at DPR 3 and high-quality WebP encoding, including all five module states. Reduced-motion and unavailable-WebGL paths use these images.

Measured browser captures before/after at the same viewport: desktop 1440×1000 DPR2 framebuffer 1948×1051→3259×1757; phone393×851 DPR3 framebuffer479×478→1437×1434. Antialiasing false→true in both. These measurements use Chromium software WebGL for reproducible inspection and are not GPU performance measurements.

Runtime captures are in workspace `work/quality-before.json`, `quality-after.json` and corresponding screenshots. The scene source and local renderer scripts are included in the project.
