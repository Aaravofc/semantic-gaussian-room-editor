# Experimental Browser Viewer (Unreliable)

**Status: experimental, not a supported or reliably working project outcome.**

This folder contains a Three.js and Gaussian-rendering browser prototype. It attempts to display a canonical splat with semantic proxies and supports proxy/scene controls, but its current behavior is unreliable. It should not be used as evidence of working object-level editing or as the primary demonstration of the project.

The core research project is the Python reconstruction, segmentation, multiview semantic association, and constrained-training workflow described in the [main README](../README.md).

## What the prototype is designed to do

- Display a reconstructed Gaussian scene and accompanying semantic proxies.
- Filter semantic overlays and apply transformations to proxies or the displayed scene.
- Store proxy edit state without rewriting the underlying Gaussian scene.

**Important:** moving, removing, or restoring a proxy does not modify the object's member Gaussians. A proxy interaction can appear successful without achieving real object isolation or editing.

## Existing synthetic demo (for debugging only)

The repository includes a synthetic scene. A hosted experimental build may be accessible at <https://aaravofc.github.io/semantic-gaussian-room-editor/>, but it is **not a validated project demo**.

To inspect the local prototype from the repository root:

```bash
node viewer/server.js \
  --data-root "$PWD/demo/scan_demo" \
  --scan scan_demo \
  --output "$PWD/demo/scan_demo/scene_edit_state.json"
```

Then open <http://127.0.0.1:5177/viewer/>. Modules are loaded from external CDNs, requiring an internet connection. Results may fail or be visually incorrect.

Expected inputs can include `splat_labeled.ply`, `splat.ply`, `semantic_scene_manifest.json`, `object_bounding_boxes.json`, and an optional colored point-cloud diagnostic.

The viewer remains in version control for possible future debugging and experiments; it is not part of the principal research claims.
