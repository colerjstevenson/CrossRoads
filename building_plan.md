# Modular building system plan

## Goal

Add street-facing modular buildings to CrossRoads using the existing hand-drawn
artwork. Generate rows around both single roads and cross-shaped intersections,
then allow individual buildings to be adjusted. Keep the existing Python,
Tkinter, Pillow renderer, project workflow, still images, GIFs, and PNG
sequences.

Buildings remain fixed in world space while the camera rotates. Hide near-side
buildings as a cutaway; hidden buildings also stop blocking pedestrians. Visible
buildings must occlude characters and be avoided by automatic pedestrians.
Hand-drawn pedestrian routes and the dog interaction should report conflicts
instead of silently changing the user's choreography.

This is a plan, not an implemented feature. Preserve older project files and
defaults; opening an old shot must leave buildings off and its existing
appearance and behavior unchanged.

## Actual artwork inventory

The source directory is [Animations/Enviroments/Buildings](Animations/Enviroments/Buildings).
Keep the existing spelling `Enviroments` and filenames; do not rename, alter, or
regenerate the artwork.

| Asset group | Actual files | Canvas | Meaning |
|---|---|---:|---|
| Ground front walls | `groundfloor\front_walls\ground_front_walls0000.png` through `0002.png` | 768 x 512 | Three wall drawings: static variation or boil frames |
| Ground side walls | `groundfloor\side_walls\ground_side_walls0000.png` through `0002.png` | 512 x 512 | Three wall drawings: static variation or boil frames |
| Ground features | `groundfloor\feature\ground_features0000.png` through `0002.png` | 768 x 512 | Three complete, transparent facade overlays: shopfront, entrance, and storefront/awning |
| Upper front walls | `upperfloor\front_walls\upper_front_walls0000.png` through `0002.png` | 768 x 384 | Three wall drawings: static variation or boil frames |
| Upper side walls | `upperfloor\side_walls\upper_side_walls0000.png` through `0002.png` | 512 x 384 | Three wall drawings: static variation or boil frames |
| Upper feature | `upperfloor\features\upper_features0000.png` | 768 x 384 | One transparent strip along the lower edge; always show it on upper floors |
| Upper windows | `upperfloor\windows\windows0000.png` through `0002.png` | 256 x 320 | Three different window styles, **not** animation frames |
| Rooflines | `roofs\roofs0000.png` and `roofs0001.png` | 768 x 128 | Two different transparent front roofline designs, **not** animation frames |

There are currently 21 PNGs. The walls contain crayon texture and partial
transparency, and the front and side artwork have different reddish-brown
tones. The feature overlays already contain multiple details: for example,
the shopfront combines windows, a door, and a sign. Do not treat those details
as separate files or attempt to extract them.

### Asset dimensions

The three upper side-wall images were updated to **512 x 384**, matching the
upper front-wall height. Validate all dimensions when buildings are enabled
and explain any mismatch with the offending path and expected and actual
dimensions. Do not stretch, crop, tile, or overwrite the user's source art to
hide a mismatch.

### Asset interpretation

- Choose ground feature, roofline, and window style as stable alternatives;
  do not cycle these files as animation. Ground features are drawn over their
  corresponding full-size front wall using their existing canvas alignment.
- Choose **one window style per building** and reuse that style on all its
  upper floors. Use predefined two- and three-window layouts, rather than
  manual placement of individual windows. Preserve the 256 x 320 artwork's
  full canvas and transparency; some windows extend to the canvas edges.
- Draw the upper feature strip on **every** upper floor, at its existing
  full-canvas position. Draw windows and strip above the wall.
- When wall boil is off, choose a reproducible random wall drawing per
  building and hold it. When boil is on, cycle through the three wall drawings
  at a configurable hold rate. Synchronize front, side, and floor wall indices
  within a building; a stable per-building starting frame provides variety.
  Windows, rooflines, and features remain fixed in either mode.
- Preserve the original artwork colors when wall tint is disabled. Offer wall
  color variation without changing the feature, window, or roof colors, and
  retain the crayon texture and the front/side shading difference.
- Put an opaque, wall-colored backing behind the wall texture so pedestrians
  do not show through its partially transparent brush marks. Composite the
  original texture over the backing; do not make the texture itself uniformly
  opaque. The backing and optional tint must be stable across boil frames,
  preserve the original look as closely as possible, and use an appropriate
  darker side color. Validate the visual result with the actual artwork.

## Proposed geometry and layout

- Use the established 128-pixels-per-world-unit proportions as the starting
  convention: building front width 6 units, depth 4 units, ground-floor height
  4 units, upper-floor height 3 units, and roofline allowance 1 unit. The
  existing default pedestrian height is 1.75 units. The dimensions are
  editable design parameters in the implementation, not changes to the PNGs.
- Construct a footprint rectangle and project the front and visible side
  surfaces through the existing scene camera. Composite each floor's wall and
  its flat front details in the original facade coordinates before projecting.
  Place roofline art above the last upper floor, or above the ground floor if
  a building has no upper floors. A plain top fill is sufficient; detailed
  roofs, rear facades, and 3D awnings are out of scope.
- For a concrete starting window layout on the 768 x 384 upper-front canvas,
  scale each 256 x 320 window to 192 x 240 without cropping. Place their
  top-left coordinates at `(128, 50)` and `(448, 50)` for two windows, or
  `(48, 50)`, `(288, 50)`, and `(528, 50)` for three. These are initial
  template coordinates to verify visually against all three actual windows;
  adjust them before implementation if artwork review reveals a problem.
- Keep each floor's full-size feature overlay aligned to the corresponding
  front wall. Features and rooflines are flat facade art; do not infer holes,
  extruded geometry, independently editable signs, or separately moving doors.

## User workflow

1. Add building controls to **World**. Buildings start disabled in existing
   shots and projects. Provide a visible enable toggle, row-generation
   controls, a seed, floor-count range, wall tint controls, and a boil toggle
   with hold rate. A building's unchanged/original wall colors must be an
   explicit option.
2. Generate finite rows beyond the road and sidewalk. Support both existing
   road modes:
   - **Single:** generate a row along each side of the road.
   - **Cross (+):** generate rows along the road arms around the four outside
     corners, facing their adjacent road. Keep footprints out of both road
     arms, sidewalks, and the intersection; prevent overlap between rows at
     corners. If requested density or spacing cannot fit, report it clearly
     rather than overlap buildings.
3. Use the existing camera and preview ground-coordinate mapping for selecting,
   adding, moving, and removing whole buildings. Allow editing a building's
   floor count, window style, roofline, ground feature, wall color, and floor
   window-layout choice. Do not require manual positioning of each window or
   other facade detail.
4. Persist generated buildings as explicit, stable-ID per-shot instances,
   including position, street-facing direction, chosen designs, wall-frame
   seed/phase, and manual edits. Generation uses a deterministic seed; a new
   explicit Regenerate action must warn before replacing manually edited
   buildings. Merely changing another setting must not destroy those edits.
5. Apply the same building geometry, selections, tint, cutaway, and boil frame
   in preview, shot cards, stills, GIFs, and PNG sequence exports. The existing
   editor-versus-saved-shot and explicit **Update shot** behavior stays intact.

## Rendering and camera behavior

- Treat each building as world-anchored, not a billboard. Project front and
  side faces as vertical quads and clip safely against the camera near plane.
  Match floor boundaries and avoid visible seams or holes at front/side joins.
- Determine the near side independently for each road axis using the camera's
  ground-space direction relative to that road; hide its near-side row for
  both rendering and collision. In cross mode, handle all four corner/arm
  rows consistently. Define a deterministic tie rule for a camera exactly
  parallel to a road, and test angles around the boundary. A cutaway must not
  erase manually saved buildings from the project.
- A directly overhead view or view parallel to a facade may not show its
  front. Do not rotate buildings to fake another view. Provide a useful hint
  if the current angle cannot show a facade.
- Do not sort a whole building as one object by its center: a long wall can
  overlap a pedestrian at different depths. Implement a depth-aware
  composition approach for individual front/side surfaces and character
  sprites; preserve the current far-to-near behavior for existing scenes.
  Test foreground/background overlap at multiple positions and angles,
  including the dog and overlapping buildings. Opaque wall backing must hide
  characters behind the wall while preserving textured artwork over it.
- Include building geometry, selections, tint, cutaway, and the current boil
  drawing in relevant worker/cache keys. Avoid regenerating static art
  unnecessarily, but never reuse a stale frame or screenshot.

## Pedestrian and dog interaction

- Use the visible buildings' ground rectangles plus pedestrian clearance as
  deterministic obstacles for generated crowd routes. Support both road
  modes, multiple rectangles, and existing dog/dog-interaction avoidance.
  Ensure generated walkers neither spawn inside a building nor cross a
  footprint on any route segment, including between sampled animation frames.
- If an automatic route has no feasible path, report the blocked condition
  rather than silently walking through a wall or pretending generation
  succeeded. Detours must still enter and exit outside the frame and remain
  deterministic when scrubbing, rerendering, and exporting.
- Warn about conflicting custom-pedestrian and imported-walker routes;
  prevent committing or exporting an invalid route until it is adjusted. Do
  not silently reroute a manually drawn path. Validate petting approach,
  return, and dog-follow paths; explain conflicts rather than changing them.
- Recompute visibility and obstacle checks after camera rotation. A building
  removed by the near-side cutaway is intentionally nonblocking, so a route
  may legitimately change or become invalid as the camera moves. Explain
  this in the interface and documentation.

## Implementation steps

1. **Baseline and compatibility:** run the existing focused suite and note
   any pre-existing failures. Add typed, picklable per-shot building settings
   and instances. Extend project/default parsing with disabled/empty defaults
   for older files; preserve existing validations, relative paths, editor
   state, and spawned-worker constraints. Do not change old rendered pixels
   when buildings are disabled.
2. **Asset loading:** load the existing built-in PNG groups from
   `Animations\Enviroments\Buildings`, using their actual names and semantic
   categories rather than a new speculative asset-kit format. Validate
   required files, frame counts, dimensions, and image readability; provide
   explicit path-specific errors. Windows and rooflines are alternatives,
   while wall drawings are the only boil frames. Keep source images read-only.
   Cache decoded art and invalidate caches when necessary.
3. **Facade assembly:** add wall backing and optional tint, preserving
   hand-drawn texture and relative front/side shading. Composite the selected
   ground overlay, upper windows, and mandatory strip on the correct wall
   canvases; then add the selected roofline. Keep asset alpha intact for
   features, windows, and rooflines. Test original and recolored output on
   light and dark scene backgrounds with real artwork.
4. **Projection and cutaway:** implement world-space building footprints,
   projected front/side faces, camera-based cutaway for both road modes,
   and depth-aware occlusion. Preserve smooth, deterministic frame selection
   and near-plane handling. Check how rooflines meet side walls.
5. **Rows and editing:** generate seeded, non-overlapping rows along single
   roads and intersection arms. Implement whole-building preview selection
   and editing, explicit regeneration, validation, shot persistence, and
   responsive worker updates.
6. **Avoidance:** add obstacle-aware automatic routes and the explicit
   validation/error workflow for custom and dog-interaction routes. Compose
   building avoidance with existing dog obstacles; do not alter scenes with
   buildings disabled.
7. **Documentation and verification:** update the README with asset paths,
   side-wall dimensions, controls, wall animation versus design
   alternatives, camera cutaway, collision behavior, and color handling.
   Run `python -m unittest test_backgrounds test_sequences` and focused new
   tests, then verify the GUI and representative still/animation exports.

## Verification and acceptance

- All 21 current asset paths are accounted for. The upper side-wall
  images are 512 x 384; missing or invalid images produce actionable errors.
- Static wall selection is deterministic and varies by building; boil cycles
  only wall images at the configured hold rate. Each building keeps its
  chosen window style across all upper floors; feature and roofline
  alternatives do not animate.
- Ground overlays align to the wall; two- and three-window templates fit all
  three window designs; the upper strip appears on each upper floor. Opaque
  backing hides characters without flattening the crayon artwork.
- Single-road and cross-intersection rows stay outside roads and sidewalks,
  do not overlap one another, and are editable and reproducible after
  save/load. Test cutaway and depth around camera-angle boundaries.
- Automatic pedestrians avoid visible building rectangles and the dog;
  impossible routes and manual/dog-interaction conflicts are reported. Hidden
  near-side buildings do not block paths.
- Rendering agrees across preview, still, GIF, and sequence export;
  cancellation and spawned-worker behavior remain responsive. Old projects,
  defaults, and shots with buildings disabled continue to load and render as
  before.

## Not included initially

Detailed rooftops, rear facades, building backs, separate editing of doors or
signs within a ground-feature overlay, individually dragged windows,
balconies, vehicles, moving buildings, a GUI-toolkit migration, general crowd
simulation, and automatic rerouting of custom pedestrian or dog interactions.
