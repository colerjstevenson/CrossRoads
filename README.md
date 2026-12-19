# CrossRoads

CrossRoads is a small Python/Tkinter art tool for creating a stylized,
three-quarter-view crosswalk scene. It combines hand-drawn, crayon-textured
stripes and road texture with animated pedestrians and a dog. Use the GUI to
adjust the scene, preview motion, and save a still image or an animation.

## Run it

You need Python 3.10 or newer, Pillow, and NumPy. Tkinter must also be
available in your Python installation (it is included with most standard
Windows Python installers).

Install the Python packages if needed:

```powershell
python -m pip install Pillow numpy
```

From the workspace root, launch the application:

```powershell
python crosswalk_generator.py
```

The Crosswalk, World, Buildings, Crowd, Shadows, Dog, and Custom Pedestrians tabs control the scene. When
**Animate preview** is off, the preview shows the first frame unless you are
scrubbing the Custom Pedestrians timeline or the viewer frame slider. The viewer
controls can play a shot or show a lightweight **Motion preview** using arrows
or simple bodies, with optional trails. This preview is separate from the
textured, full-quality output. **Save PNG…**
exports the displayed frame at the selected output dimensions. **Save
Animation…** exports numbered PNG frames and a GIF; animations containing
pedestrians play once so walkers do not jump back to their starting positions.
Slider values can also be typed directly; press Enter or leave the field to
apply them. The arrows step decimal settings by 0.01 and counts by 1.
The automatic crowd continuously replenishes: after a walker fully exits,
its slot sends a newly styled pedestrian in from a valid offscreen entrance.
Arrivals are staggered and skip unnecessary invisible route excursions so the
shot stays populated rather than starting full and progressively emptying.
**Maximum people** remains a hard cap across the whole frame, not an exact
visible count; short natural dips can occur during handoffs or congestion.
Custom and imported pedestrians are independent of this limit.
There is no looping toggle. Older projects and saved defaults still load,
including their former looping setting, but arrivals now always get new looks.
Layouts without a fully offscreen entrance and exit on a walkable route report
an error; adjust the camera, sidewalks, buildings, or dog clearance rather than
allowing visible pop-ins.
**Personal space** sets how close walkers prefer to pass one another, and
**Steering strength** controls how strongly they avoid other walkers and
obstacles. Automatic walkers ease changes in movement as they steer and turn
corners, while still respecting walkable boundaries and obstacle clearance.
Their displayed facing also stays stable through small steering adjustments.
On single-road crossings with sidewalks, automatic walkers use the crossing
width and bend locally around the dog's keep-away zone when space permits.
In the Dog tab, **Dog blinks occasionally** is on by default and adds brief,
irregular blinks when the dog faces the camera. Turn it off to keep its eyes
open. Blink timing is consistent across previews and exports; short animations
may end before the first blink, and looping GIFs repeat the captured pattern.
The dog watches nearby automatic, custom, and imported pedestrians using the
same smoothed gaze. Dog-petting and following animations take precedence during
their interaction.
In the Shadows tab, **Show all shadows** turns both character shadows and curb
shading on or off. **Show character shadows** applies to both pedestrians and
the dog. Choose **Contact** for short shadows or **Cast** for longer shadows
that follow the same world-space direction as curb shading. Adjust **Direction**
in degrees (0 points along positive scene X; 90 along positive scene Y),
**Length** as a percentage of the original length, **Sharpness**
from soft to hard, and **Distance from feet** to push shadows away from each
character along the shadow direction (as a percentage of the character's height,
from -100 to 100; `0` keeps shadows touching the feet and negative values pull
them back toward the light, under or behind the character). The default 45° direction, 100% length,
100 sharpness, and 0 distance preserve the original appearance. Contact shadows are small, foot-centered ground
blobs, so direction rotates their axis; cast shadows follow
each character's current drawing, meet its feet (unless distance is set), and retain its textured edges. Shadows vary
subtly at the **Frames per dog / road drawing** interval, even when stripe
wobble is off. They are enabled by default and appear in previews, stills,
animations, and sequence exports. Buildings do not currently cast shadows.
In the Crosswalk tab, **Camera up/down (%)** moves the camera vertically
relative to its view without changing **Camera tilt**. Increase it to move the
dog lower in the frame, or decrease it to move the dog higher. The shift is a
percentage of the unshifted view width, and `0` keeps the original framing.
This setting is saved per shot and applies to previews and exports.

In the World tab, **Choose backgrounds…** selects one or more images as
road textures; selecting multiple images replaces the previous selection and
cycles them in the file chooser's returned order. With background animation
enabled, they advance every **Frames per dog / road drawing** frames, even
when stripe wobble is zero. **Use default**
restores `BG.png`. The preview and exports use the same sequence.
**Animate background** and **Animate stripes** are on by default and can be
controlled independently. Turning off background animation holds the first
road image and texture position throughout the shot; turning off stripe
animation holds the first stripe drawing. The wobble slider controls motion
strength for both when enabled. Characters and their shadows still animate.
**Perspective background (match camera)** is enabled by default and projects
the texture onto the ground plane using the scene camera; turn it off for a
flat background.
Background tiles keep the source image's orientation and repeat without
mirroring, so diagonal strokes retain a consistent direction.
Use **Set defaults** to save the current scene settings for future launches;
they are stored in `~/.crossroads/defaults.json`, including selected image
paths, so keep those files available.

## Sidewalks and grass

In the **World** tab, independently enable **Show sidewalks** and **Show grass**.
Both start off, including when loading older project files.
Enabling either option defines a road boundary using **Road width (world units)**;
crosswalk stripes stop at its edges. Single mode has sidewalks on both sides of
one road. Cross (+) mode has two intersecting roads, with sidewalks around the
four outside corners. When sidewalks are shown in Cross mode, the roads,
sidewalks, and four road-arm crossings rotate 45 degrees relative to the
retained central + crossing. The central crossing connects opposite sidewalk
corners, and automatic pedestrians can use both it and the four outer crossings.
They can take a central crossing around the dog when its clearance and the
crossing width leave enough room; otherwise they use other available routes.
Very large clearances may require adjusting the scene.
Road-aligned buildings follow this rotation. This layout applies automatically
to existing Cross-mode shots with sidewalks; manually placed characters and
custom routes keep their saved positions, and any new building conflicts are
reported.

**Sidewalk width** and **Slab length** control rows of slightly irregular pavement
slabs with narrow seams. Grass starts beyond the sidewalks, or directly at the
road edge when sidewalks are off. With grass off, pavement remains beyond the
sidewalks. The **Sidewalk** and **Grass** colors tint the same selected background
texture, retaining its tonal variation; grass is textured ground, not blades.
The texture follows **Animate background**, background zoom, and the drawing hold.
Slab positions stay fixed. Even with flat background texturing selected, surface
boundaries follow the camera perspective.

**Show sky** adds a sky tinted with the **Sky** color using the selected
background texture and its animation settings. **Sky horizon (% from top)**
places a horizontal boundary in the frame: `0` shows no sky and `100` fills the
background with sky. This is an artistic screen-space boundary, independent of
camera tilt; buildings and characters remain in front of it. Sky is off in
older projects.

**Curb shadow strength** adds subtle edge shading; `0` turns it
off. This only suggests a raised sidewalk: it does not change pedestrian routes,
character heights, or character shadows. World settings are saved per shot,
in projects, and with **Set defaults**. Background controls and **Road base**
are now in World; camera and stripe controls remain in Crosswalk.

## Modular buildings

In the **Buildings** tab, enable **Show buildings** to generate buildings
automatically. Set the seed, number and spacing of buildings per row, the
upper-floor range, dimensions, optional world wall tint, and wall-animation
hold there, then choose **Apply settings**. Single mode creates a row on each side
of the road; Cross (+) creates eight finite rows around the intersection, plus
one corner building at each of the four corners. Each corner has two front
facades meeting at an outward edge instead of a recessed pair of side walls.
Corner buildings use a square footprint sized by building depth, with matching
designs and rooflines on both street-facing walls. Existing saved layouts stay
unchanged; choose **Regenerate** in Cross mode to add the new corners.
Use **Gap behind sidewalk** to configure the clearance from the sidewalk's outer
edge to the buildings; zero places them directly at that edge. Rows move with
road or sidewalk width changes without replacing individual designs. Invalid or
overlapping placements are reported instead of being silently dropped.

Use the building list or **Select** and click a visible footprint in the
preview. **Edit** changes the upper-floor count, window style and layout, ground feature,
roofline, and wall color. **Remove** deletes the selected building. The list
also includes buildings hidden by the cutaway. Changes belong to the editor
until **Update shot** is used. Generated instances and their edits are saved
per shot. Changing a generation setting does not replace them; Regenerate
applies a new seed, row count, or spacing, or creates rows for a different road
mode, and asks before replacing manually edited buildings.

Newly generated buildings each receive a seeded random wall color, shared by
their front, side, and all floors; changing the seed and regenerating can change
the colors. Flat roof tops are grey. Choose **original** when editing an
individual building to restore its artwork colors. The opaque backing prevents
characters showing through the crayon texture, and side-wall shading remains
darker. Each building uses one window style across its upper floors, with a
two- or three-window layout and the original upper feature strip. Ground
features, windows, and rooflines are fixed design alternatives. Only wall
drawings animate when **Animate wall drawings** is on; their frame hold is set
in the Buildings tab.

Apart from automatic road and sidewalk alignment, buildings remain fixed in
world space. The row on the camera-near side of
each road is hidden as a cutaway and is also nonblocking; at a parallel-angle
tie, both rows for that axis remain visible. Corner buildings are cut away if they are on
the near side of either street they face. Overhead and parallel views may
show little or none of a facade. Rotating the camera changes which buildings
block paths. Automatic pedestrians use the crossings and, when shown, sidewalks
instead of walking behind buildings. When both are available, the crowd is
distributed between crossing and sidewalk routes according to their visible
capacity, with at least one slot for each when both are visible and the maximum
allows it. A close-up showing only a sidewalk sliver assigns more walkers to the
crossing instead of queuing half the crowd outside the image. Initial walking
progress is spread through the same journeys later arrivals use. Sidewalk routes
extend into the visible street even when their crossing endpoints start outside
the frame.
Without sidewalks, they follow the crossing band to enter or exit the frame;
when grass or buildings bound the road, they stay within its painted crossing.
When a crossing is blocked, walkers use a clear sidewalk or turn back along
a valid route. Some geometric endpoints can remain visible when a sidewalk
approaches the horizon. Where possible,
walkers follow a connecting corner sidewalk between fully offscreen entrances
and exits instead of repeatedly returning to the same edge.
Visible turns keep the same appearance; replacement only happens after the
actual walker clears the image, with a hidden frame separating journeys.
If no journey has safe hidden boundaries, the layout is rejected. With sidewalks
enabled, walkers stay on the sidewalks and painted crossing bands, not unpainted
diagonal shortcuts through the intersection. Dog-interaction avoidance reserves
a conservative clearance around the interaction paths, so
some crowded layouts may need adjustment. Conflicting custom, imported, petting, return, or
dog-follow routes are reported and cannot be committed or exported until
adjusted.

The built-in art remains in
`Animations/Enviroments/Buildings`: ground front/side walls and features,
upper front/side walls, the upper feature strip, windows, and rooflines. The
upper side walls must be 512 × 384 pixels. All 21 PNGs are checked when
buildings are enabled; errors name the file and expected dimensions. Building
settings and instances use disabled and empty defaults for older projects.

## Custom pedestrians

The **Custom Pedestrians** tab starts empty. It is independent of the automatic
crowd and works even when the automatic crowd is disabled.

1. Click **Add pedestrian**. Pick colors for the legs, arms, head, and hair,
   choose a hair variant, and set **Speed** in world units per second. Use
   **Size…** to set that pedestrian's height in world units. Until you set an
   individual height, the pedestrian uses the Crowd tab's **Person size**.
2. Click **Draw route / place**. In the shot preview, click the start, any waypoints,
   and the stop, then click **Finish route**. Use **Undo point** to correct your
   last click. Drawing a new route replaces the old one only when you finish it.
3. Use the **Scrub** row to preview a frame. In the **Walk** lane, drag the
   middle of the block to change when walking starts, or drag an edge to
   resize it. Shorter blocks walk faster and longer blocks walk slower, so
   the pedestrian still completes the full route. They wait at the start
   before the block and stay at the stop afterward.
4. Optionally use **Add clip** to select a layered PNG folder and set an
   inclusive frame range. Drag or resize clips in the **Animation** lane,
   before, after, or over the Walk block. Clips can't overlap each other on
   that lane. They change the drawing, not the movement: during the Walk
   block the pedestrian keeps moving, and outside it the clip plays in place.
   The clip uses one drawing per shot frame and repeats if its block is longer
   than the source. Outside clips, the built-in drawings are used.

Each clip folder needs `legs`, `arms`, `head`, `hair_male`, and `hair_female`
subfolders like [the built-in walk cycle](./Animations/walk_forward). Each
subfolder needs the same consecutive frame numbers at the end of its PNG
filenames (for example, `walk_arms0001.png`). All layers must share the same
canvas size; use transparency to align the parts. Clips can have any positive
number of frames. Folder references are saved with the shot, not copied. If a
folder moves, select its block and use **Edit / relink**. Custom pedestrians
are saved in projects, not in startup defaults.

### Imported side-view walkers

Click **Add imported…** and choose a folder of consecutive numbered PNG
frames, such as `Animations/oldman_walk`. Export the frames from Krita first;
`.kra` files cannot be imported directly. Frames must share a canvas size and
include transparency. Their original colors are preserved. The artwork should
face left: it flips automatically for rightward travel in the camera view.
On a vertical segment it keeps the preceding horizontal facing, or faces left
if there is none.

To animate an imported character in place, click **Draw route / place**, click
its position in the preview, and click **Finish route**. The animation repeats
from the first shot frame, advancing one drawing per shot frame, in the artwork's
original orientation. Use **Size…** to adjust it. To reposition it, repeat those
steps; to make it walk instead, add at least two route points.

For walking, draw a route and use the same speed, size, and Walk timeline controls as other
custom pedestrians. **Stride…** sets the distance traveled per animation cycle,
in pedestrian heights. The cycle follows distance, so its effective frame rate
changes with speed; the first drawing is held when not walking. Walkers hold
their visible position and shadow between drawing changes instead of sliding,
and still reach the route's endpoint at the end of the Walk block.

Imported walkers cannot use the built-in color controls, layered clips, or dog-petting
drawings. Use **Relink walk…** if the folder moves. Project files reference the
folder rather than copying the artwork, and save its path relative to the
project where possible. Missing folders are reported and block export.

### Petting the dog

Select a custom pedestrian, draw the entry route/waypoints, enable **Show dog**,
then select **Pet dog, then leave together**. Only one pedestrian can interact
with the dog per shot. The final approach to the dog and the reversed return
route are generated automatically. The entry leg extends outside the image so
the pedestrian enters naturally and both characters can leave completely.
The Walk block becomes **Approach**: its duration covers the resolved approach,
including the off-screen extension and final petting stop. Resize it to adjust
walking speed. Set **Pet seconds** and click **Apply** to repeat the petting
drawings for that duration. Generated **Pet** and **Return + dog** blocks show
the rest of the sequence; imported clips cannot overlap the petting interval.

Use **Position petting pose** to pause at the petting frame. The preview
temporarily zooms in on the dog (up to 4x) and hides route lines, dots, and labels.
Drag in the preview to align the pedestrian's hand with the dog, or use
**Left / Right / Up / Down**
with the **Nudge (preview px)** step for fine adjustments. **Reset** restores
automatic placement; **Done positioning** restores the normal view and route
guides. The close-up is preview-only and does not change the shot camera or
exports. Positioning moves the actual petting stop, not just its drawing,
so the approach and return remain
connected. Positioning preserves the Approach block's duration. The offset is
saved per pedestrian in ground coordinates and does not depend on export size.

The dog receives the excited overlay while being petted, then follows the return
path until fully off-screen. Automatic crowd walkers steer around the pedestrian
and moving dog; this is local steering, not general crowd collision simulation.
Shadows and normal depth layering follow the adjusted positions.
The timeline warns if the shot cuts off the interaction. **Fit sequence**
explicitly increases Cycles enough to include the dog's exit; shot length never
grows silently.

The built-in petting cycle currently uses male hair for both hair variants.
Female walking hair is unchanged. The supplied dog-walk art only shows the back
view, which is used even when moving toward the camera. Interaction drawings use
the Dog tab's **Frames per dog / road drawing** hold. Shots without the interaction
keep their existing behavior.

## Shot sequences and projects

Use the **Sequence** panel below the preview to assemble shots:

1. Set up a shot, then click **Add to sequence**. The card stores a separate
   copy of all settings and shows frame one, even if the preview is animating.
2. Drag a card by its image or details to change the order, or use its **<**
   and **>** buttons. The highlighted card indicates the drop position.
   **Remove** deletes a shot after confirmation.
3. Click **Edit** to load a shot into the scene controls. Click **Update shot**
   to apply your changes to that card, or **Done editing** to leave it.
   Changing controls alone never changes a saved shot.
   To copy the current tab's settings to every shot in the selected sequence,
   choose **Apply current tab to all shots** and confirm. Other tabs' settings,
   placed buildings, and custom pedestrians stay separate in each shot. The
   Custom Pedestrians tab has no bulk-copyable settings. On the Buildings tab,
   use **Apply settings** first. If the copied settings conflict with a shot,
   no shots are changed. Save the project to keep the result.
4. Use **New**, **Rename**, **Delete**, and the sequence selector to manage
   multiple sequences. Names must be unique and valid Windows filename prefixes.
5. Click **Render sequence...** to export the selected sequence to a folder.
   Frames are named `Sequence1_shot1.0001.png`, `Sequence1_shot1.0002.png`,
   then `Sequence1_shot2.0001.png`, and so on. Shot numbers follow card order;
   frame numbering restarts for each shot. Export to the same folder again to
   reuse unchanged shots, renumber moved shots, and render new or changed shots.
   Select **Force all** to render every shot again.

Each shot keeps its own dimensions, FPS, and **Shot length (seconds)** setting.
Its frame count is the shot length multiplied by FPS. Older projects using the
Cycles setting still load; it is converted to a duration without rewriting the
source file. PNG frames do not contain playback FPS metadata; use each card's
FPS when importing into an editor.
Sequence export writes PNGs only, not a combined GIF or video.
Progress appears beside the scene controls. Sequence rendering and **Save
Animation…** run in a single background worker process so the window stays responsive.
**Cancel task** stops before the next frame/write and retains staged work for
retry. A previous completed export is not replaced until the update is ready.
An in-progress render, write, or GIF encoding must finish before cancellation
is acknowledged; a high-resolution frame or final update may take a while. Rendering locks
editing/export controls and pauses animated preview until the worker finishes
or acknowledges cancellation.
Sequence exports keep tracking information and staged work in the output
folder's `.crossroads-renders` directory; keep it with the PNGs for future
incremental exports. Only complete, verified shots are reused. Changes to
referenced artwork, shot settings, or rendering code invalidate affected
renders; restart the application after changing its rendering code. Missing
frames are rerendered, while externally modified tracked frames are reported
instead of overwritten. Removed shots' tracked frames are removed on a
successful update. Unrelated files are not changed. Before the first tracked
export over matching untracked sequence frames, the application lists them and
asks for confirmation before replacing them. Interrupted final updates are
recovered on the next sequence export; filesystem operations cannot make all
PNG replacements appear simultaneously. Save the project to preserve shot
identities between application sessions.

The **Project** menu provides **New project**, **Open project...**, **Save
project**, and **Save project as...**. A JSON project saves all named sequences,
their shots and order, the selected sequence, and the current editor setup.
Saving a project does **not** implicitly update the shot being edited: the
editor setup is saved separately. An asterisk in the title indicates unsaved
project changes; opening/new/closing prompts to save, discard, or cancel.
New projects start with the built-in scene settings.

Background images are referenced, not bundled. Paths are saved relative to
the project file where possible, so keep those images available and preserve
their relative locations when moving a project. Invalid projects or missing
backgrounds are reported without replacing your current work. **Set defaults**
still only changes startup scene settings; it does not save sequences.
Project validation runs in the background. Once a valid project is opened,
shot cards initially show **Loading preview...** and their thumbnails fill in
progressively; the editor preview is also rendered in the background. Editing
a shot or switching projects discards outdated preview results. **Cancel task**
can cancel an in-progress project load without replacing the current project.
All background jobs share one worker process rather than rendering multiple
full-resolution frames simultaneously. Animated preview also renders there,
reusing its shot renderer between frames, and waits while the worker is busy.
The first background job starts that process; later jobs reuse it.
JSON setups without a saved shadow style use cast shadows; existing shadow
settings are preserved. Opening an older project does not rewrite it: the file
is updated only when you save it. Turn shadows off in individual shots to
retain their previous appearance.
Older projects and saved defaults without a blink setting enable blinking;
the toggle is saved separately for the editor and each shot.
Older projects and saved defaults preserve their combined background/stripe
animation setting when opened. Both toggles are saved separately for the
editor and each shot.

## Workspace contents

- `crosswalk_generator.py` — GUI, scene parameters, camera projection, road
  and stripe rendering, and image/animation export.
- `sequence_export.py` — incremental sequence tracking and recoverable output updates.
- `crowd.py` and `dog.py` — pedestrian sprites and motion, dog animation,
  obstacle avoidance, and compositing.
- `BG.png` — road texture used by the renderer.
- `Animations/` — layered walk cycles and dog frames used by the crowd and dog
  renderers. These files are required at their current paths.
- `Renders/` — rendered stills, frame sequences, GIFs, and a full render.
- `krita/`, `comp.blend`, and `Sketch_V2.bundle` — associated art and
  animation-project files.
- `reference/` — visual references; `aufio/` — audio clips.
- `crosswalk_single_0deg.png` — an example exported image.

## Notes

There is no dependency manifest. Run the focused background and sequence tests
with `python -m unittest test_backgrounds test_sequences` (Tkinter must be available). The
application is launched as a desktop GUI rather than a command-line renderer.
The tests cover pixel-equivalent rendering optimizations, real-process
loading/preview/export, UI heartbeats, cancellation, and partial-output failures.
See [agent_info.md](agent_info.md) for code structure and practical guidance
when changing the project.
