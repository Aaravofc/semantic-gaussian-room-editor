# Project Summary

## Project title
Semantic 3D Room Reconstruction and Object Segmentation

## Core idea
3D Gaussian Splatting can reconstruct an indoor scene, but a visual reconstruction alone does not provide reliable object identities. This project explores associating object masks across registered camera views with Gaussians in one shared room reconstruction, with follow-on experiments to improve object/background separation.

## One-line description
An experimental computer vision pipeline combining indoor 3D Gaussian reconstruction, tracked multiview object masks, and semantic evidence attached to the reconstructed scene.

## Resume-ready bullets
- Developed a prototype for reconstructing indoor scenes from registered images and associating individual object labels with a shared 3D Gaussian representation.
- Integrated Grounding DINO detection and SAM 2.1 mask propagation with visibility- and overlap-aware multiview semantic association.
- Implemented experimental foreground/background and geometric containment constraints in a Splatfacto training variant to investigate object isolation.

## Application description
I am exploring how to turn a visually reconstructed room into an object-aware 3D representation. I use a full-room Gaussian Splat as the shared scene, track object masks across camera views with Grounding DINO and SAM 2.1, and aggregate evidence to label Gaussians while leaving uncertain assignments unknown. I also implemented an experimental Splatfacto variant to study separation between objects and background. The main next step is controlled evaluation on held-out room views; I am not yet claiming measurable improvement over a baseline.

## What to demonstrate
- The same coordinate frame used for camera registration, scene reconstruction, and semantic association.
- Examples of accepted and rejected masks, including occlusion or label disagreement.
- Semantic assignments with confidence and supporting-view information, plus cases of leakage or missing objects.
- Baseline-versus-constrained training results **only when reproducible measurements and comparisons exist**.

## Claims to avoid
- Reliable browser-based object editing or actual Gaussian object transforms.
- Established segmentation accuracy or reconstruction improvements without evaluation.
- Real-time performance, generalization across rooms, or production readiness.

The Three.js viewer is preserved as unfinished experimental work, not as a resume achievement.
