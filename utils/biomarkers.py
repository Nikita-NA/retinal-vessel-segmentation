"""
Biomarker Extraction Pipeline
Takes a binary vessel segmentation mask and extracts clinically relevant features:
  1. Vessel Density     — % of FOV covered by vessels
  2. Average Vessel Width (AVW) — via distance transform on skeleton
  3. Tortuosity Index   — arc-chord ratio on vessel segments
  4. Branching Point Count — junctions in the vessel tree

Then maps these to a DR Risk Flag: Normal / Mild Risk / Moderate Risk

Clinical basis:
  - Vessel narrowing (low AVW) → early DR / hypertension sign
  - High tortuosity            → diabetic retinopathy marker
  - Low density                → vessel attenuation
"""

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize, remove_small_objects
from skimage.measure import label, regionprops
import warnings


# ─────────────────────────────────────────────
# Core biomarker functions
# ─────────────────────────────────────────────

def get_vessel_density(binary_mask, fov_mask=None):
    """Fraction of FOV pixels that are vessel."""
    if fov_mask is not None:
        fov_pixels    = fov_mask.sum()
        vessel_pixels = (binary_mask * fov_mask).sum()
    else:
        fov_pixels    = binary_mask.size
        vessel_pixels = binary_mask.sum()
    return float(vessel_pixels / (fov_pixels + 1e-7))


def get_skeleton(binary_mask):
    """Skeletonize binary vessel mask to 1-pixel-wide centrelines."""
    clean = remove_small_objects(binary_mask.astype(bool), min_size=50)
    skel  = skeletonize(clean)
    return skel.astype(np.uint8)


def get_average_vessel_width(binary_mask, skeleton):
    """
    Use distance transform: at each skeleton pixel, value = distance to
    nearest background pixel = local radius. Width = 2 * radius.
    """
    dist   = ndimage.distance_transform_edt(binary_mask)
    skel_pts = skeleton > 0
    if skel_pts.sum() == 0:
        return 0.0
    radii = dist[skel_pts]
    avg_width = float(2.0 * radii.mean())
    return avg_width


def get_branching_points(skeleton):
    """
    Count junctions in skeleton.
    A skeleton pixel with 3+ neighbours is a branching point.
    """
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    neighbour_count = ndimage.convolve(skeleton, kernel, mode='constant', cval=0)
    # Branching: skeleton pixel with ≥3 neighbours
    branch_pts = (skeleton > 0) & (neighbour_count >= 3)
    return int(branch_pts.sum())


def get_tortuosity(skeleton):
    """
    Estimate tortuosity using arc-chord ratio on labelled vessel segments.
    Tortuosity = arc_length / chord_length  (1.0 = straight, higher = more curved)
    Returns mean tortuosity across all segments.
    """
    # Label connected components of skeleton
    labelled, n_labels = label(skeleton, return_num=True)
    tortuosities = []

    for region in regionprops(labelled):
        coords = region.coords   # Nx2 array of (row, col)
        if len(coords) < 5:
            continue
        # Arc length = number of pixels (approx)
        arc_len = len(coords)
        # Chord length = Euclidean distance between endpoints
        pt1  = coords[0].astype(float)
        pt2  = coords[-1].astype(float)
        chord = np.linalg.norm(pt1 - pt2)
        if chord < 1.0:
            continue
        tortuosities.append(arc_len / chord)

    if not tortuosities:
        return 1.0   # perfectly straight (fallback)
    return float(np.mean(tortuosities))


# ─────────────────────────────────────────────
# DR Risk Flag
# ─────────────────────────────────────────────

def compute_dr_risk(vessel_density, avg_width, tortuosity, branching_count):
    """
    Rule-based DR risk stratification from vessel biomarkers.
    Thresholds are indicative — can be tuned to clinical data.

    Returns: 'Normal' | 'Mild Risk' | 'Moderate Risk'
    """
    risk_score = 0

    # Low vessel density → attenuation (DR sign)
    if vessel_density < 0.08:
        risk_score += 2
    elif vessel_density < 0.12:
        risk_score += 1

    # Narrow vessels (AVW < 4px on DRIVE ~565x584 images)
    if avg_width < 3.0:
        risk_score += 2
    elif avg_width < 5.0:
        risk_score += 1

    # High tortuosity
    if tortuosity > 2.5:
        risk_score += 2
    elif tortuosity > 1.8:
        risk_score += 1

    # Low branching (vessel tree simplification in DR)
    if branching_count < 30:
        risk_score += 1

    if risk_score >= 4:
        return 'Moderate Risk'
    elif risk_score >= 2:
        return 'Mild Risk'
    else:
        return 'Normal'


# ─────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────

def extract_biomarkers(pred_mask, fov_mask=None, threshold=0.5):
    """
    Full biomarker extraction from predicted probability map.

    Args:
        pred_mask : numpy (H, W) — predicted probability or binary mask
        fov_mask  : numpy (H, W) — binary FOV mask (optional)
        threshold : float — binarisation threshold

    Returns:
        dict with biomarkers and DR risk flag
    """
    binary = (pred_mask >= threshold).astype(np.uint8)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        skeleton = get_skeleton(binary)

    density    = get_vessel_density(binary, fov_mask)
    avg_width  = get_average_vessel_width(binary, skeleton)
    tortuosity = get_tortuosity(skeleton)
    branching  = get_branching_points(skeleton)
    dr_risk    = compute_dr_risk(density, avg_width, tortuosity, branching)

    results = {
        'vessel_density':   round(density,    4),
        'avg_vessel_width': round(avg_width,   3),
        'tortuosity_index': round(tortuosity,  3),
        'branching_points': branching,
        'dr_risk_flag':     dr_risk,
    }
    return results


def print_biomarkers(biomarkers, image_name=""):
    print(f"\n{'─'*40}")
    if image_name:
        print(f"  Biomarkers: {image_name}")
    print(f"{'─'*40}")
    print(f"  Vessel Density   : {biomarkers['vessel_density']:.4f}  ({biomarkers['vessel_density']*100:.1f}% of FOV)")
    print(f"  Avg Vessel Width : {biomarkers['avg_vessel_width']:.2f} px")
    print(f"  Tortuosity Index : {biomarkers['tortuosity_index']:.3f}")
    print(f"  Branching Points : {biomarkers['branching_points']}")
    print(f"  DR Risk Flag     : {biomarkers['dr_risk_flag']}")
    print(f"{'─'*40}\n")
