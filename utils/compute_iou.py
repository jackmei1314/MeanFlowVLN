import numpy as np
import shapely
import shapely.geometry
from shapely.geometry import Polygon, MultiPoint
import matplotlib.pyplot as plt
from shapely.ops import nearest_points
from matplotlib.patches import Circle, Polygon as MplPolygon

def compute_inscribed_circle_iou(a, b, plot = False):
    """
    Compute the IoU of the largest inscribed circles of two quadrilaterals.

    Args:
        a, b: Quadrilateral vertex lists formatted as [[x1,y1],[x2,y2],[x3,y3],[x4,y4]].

    Returns:
        Inscribed-circle IoU value in [0, 1].
    """
    # Convert to numpy arrays
    a = np.array(a)
    b = np.array(b)
    
    # Build polygon convex hulls
    poly1 = Polygon(a).convex_hull
    poly2 = Polygon(b).convex_hull
    
    # Validate polygons
    if not poly1.is_valid or not poly2.is_valid:
        return 0.0
    
    try:
        # Compute largest inscribed circle
        def largest_inscribed_circle(poly):
            """Compute the largest inscribed circle centered at the polygon centroid."""
            centroid = poly.centroid
            boundary = poly.boundary
            nearest_pt = nearest_points(centroid, boundary)[1]
            radius = centroid.distance(nearest_pt)
            if plot:
                return centroid.buffer(radius), {"center": centroid, "radius": radius}
            else:
                return centroid.buffer(radius),None
        
        circle1,plot_c1 = largest_inscribed_circle(poly1)
        circle2,plot_c2 = largest_inscribed_circle(poly2)
        
        # Compute intersection and union areas
        intersection = circle1.intersection(circle2).area
        union = circle1.union(circle2).area
        
        # Compute IoU
        iou = intersection / union if union > 0 else 0.0
        
    except (shapely.geos.TopologicalError, ValueError) as e:
        print(f'Error computing inscribed circle IoU: {e}, setting to 0')
        iou = 0.0

    if plot:
        # the original methods to calculate iou by quadrilateral.
        union_poly = np.concatenate((a, b))  # Merge two box coordinates to become 8*2
        if not poly1.intersects(poly2):  # If the two quadrilaterals do not intersect
            iou_2 = 0
        else:
            try:
                inter_area = poly1.intersection(poly2).area  # intersection area
                union_area = MultiPoint(union_poly).convex_hull.area
                if union_area == 0:
                    iou_2 = 0
                iou_2 = float(inter_area) / union_area
                # The source code gives two ways to calculate IOU, the first one is: intersection part / area of the smallest polygon containing two quadrilaterals
                # The second one: intersection/merge (common way to calculate IOU of rectangular box)
            except shapely.geos.TopologicalError:
                print('shapely.geos.TopologicalError occured, iou set to 0')
                iou_2 = 0
        
        #     plot_result(a, b, plot_c1, plot_c2, iou, iou_2)
        if iou > 0.9 and iou_2 < 0.9:
            plot_result(a, b, plot_c1, plot_c2, iou, iou_2)
    return iou


def plot_result(a, b, circle1, circle2, iou, iou_2):
    """Plot two quadrilaterals and their largest inscribed circles."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot original quadrilaterals
    patch1 = MplPolygon(a, closed=True, fill=False, 
                       edgecolor='blue', linewidth=2, label='Polygon 1')
    patch2 = MplPolygon(b, closed=True, fill=False, 
                       edgecolor='green', linewidth=2, label='Polygon 2')
    ax.add_patch(patch1)
    ax.add_patch(patch2)
    
    # Plot largest inscribed circles
    if circle1 and circle1["radius"] > 0:
        circ1 = Circle((circle1["center"].x, circle1["center"].y), circle1["radius"],
                      fill=False, edgecolor='red', linewidth=2, 
                      linestyle='--', label='Inscribed Circle 1')
        ax.add_patch(circ1)
    
    if circle2 and circle2["radius"] > 0:
        circ2 = Circle((circle2["center"].x, circle2["center"].y), circle2["radius"],
                      fill=False, edgecolor='purple', linewidth=2, 
                      linestyle='--', label='Inscribed Circle 2')
        ax.add_patch(circ2)
    
    # Configure plot axes
    ax.set_aspect('equal')
    ax.autoscale_view()
    plt.title(f"Inscribed Circle IoU: {iou:.4f}. origainal IOU:{iou_2:.4f}")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(True)
    plt.show()