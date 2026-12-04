import cv2
import numpy as np
import matplotlib.pyplot as plt
import warnings
import numpy as np
import matplotlib.patches as patches
import importlib
import sys
from pathlib import Path

sys.path.append('/mnt/db/agcam')

from matplotlib.lines import Line2D

line_util = importlib.import_module("utils.line_util")
scanner_util = importlib.import_module("utils.reference_tag_util")
plant_finder = importlib.import_module("plant_finders.legacyHSV_plant_finder")
height_request = importlib.import_module("processing.height_request")
openCV_util = importlib.import_module("utils.openCV_util")

color_pallet = ['cyan', 'yellow', 'magenta', 'orange', 'pink', 'lime', 'aqua']

######################################
# BASIC GRAPHING UTILITIES
###################################

def add_point(ax, point, color='blue', size=10):
    if point == None:
        return
    x, y = point
    ax.add_patch(plt.Circle((x, y), size, color=color, fill=True))

def add_line(ax, equation, color='yellow', linestyle='--', label=None):
    slope, intercept = equation
    x_vals = np.array(ax.get_xlim())
    if slope == float('inf'):
        x_line = np.full_like(x_vals, intercept)
        y_line = np.array(ax.get_ylim())
    else:
        y_vals = slope * x_vals + intercept
        x_line = x_vals
        y_line = y_vals
    ax.plot(x_line, y_line, color=color, linestyle=linestyle, label=label)

#####################################
# REFERENCE TAG GRAPHING UTILITIES
#####################################

def add_tag(ax, tag, color='cyan', center_size=20):
    if not len(tag)==0:
        try:
            corners = tag["corners"]
            tl = corners["top_left"]
            tr = corners["top_right"]
            br = corners["bottom_right"]
            bl = corners["bottom_left"]
        except KeyError:
            warnings.warn("Tag corners not found, cannot plot tag.")
            return
        ax.add_patch(plt.Polygon([tl, tr, br, bl], fill=None, edgecolor=color, linewidth=2))
        cx, cy = tag["center"]
        ax.add_patch(plt.Circle((cx, cy), center_size, color=color, fill=True))
        ax.text(tag["center"][0], tag["center"][1], str(tag["data"]), fontsize=8, ha='center', va='center')
        ax.text(tl[0], tl[1], "TL", fontsize=8, ha='center', va='center')
        ax.text(tr[0], tr[1], "TR", fontsize=8, ha='center', va='center')
        ax.text(br[0], br[1], "BR", fontsize=8, ha='center', va='center')
        ax.text(bl[0], bl[1], "BL", fontsize=8, ha='center', va='center')
        #ax.plot([], [], color=color, label=f'Tag ID: {tag["data"]}')
    else:
        return

def plot_reference_tag(image,out_path, reference_tag):
    graph_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    W,H = graph_rgb.shape[1], graph_rgb.shape[0]
    fig, ax = plt.subplots()
    ax.imshow(graph_rgb)
    ax.axis('on')

    add_tag(ax,reference_tag)

    ax.set_title("REFERENCE TAG")

    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05),ncol=2)
    plt.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)

#####################################
# BLOB (PLANT) GRAPHING UTILITIES
#####################################

def plot_contour_and_mask(src_path, contours, mask, show_mask = True):
    print("plotting contour and mask")
    src_path = Path(src_path)
    out_path = Path(str(src_path).replace(".jpg", "_blobplot_out.jpg"))

    #read image & get sizes
    image = cv2.imread(str(src_path))    
    graph_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    W,H = graph_rgb.shape[1], graph_rgb.shape[0]

    #setup graph with img bg
    fig, ax = plt.subplots()
    ax.imshow(graph_rgb)
    ax.axis('on')
    color = 'cyan'

    try:
        if(show_mask):
            add_mask_to_plot(ax,mask)
        #add_contours_to_plot(ax,contours,color)
        
        plt.savefig(str(out_path), bbox_inches="tight")
        plt.close(fig)
        print(f"Contour and mask successfully plotted, saved to: {out_path}")
    except Exception as e:
        plt.savefig(str(out_path), bbox_inches="tight")
        plt.close(fig)
        print(f"No blobs plotted, returning blank image at {out_path}. Exception: {e}")

#vibecoded for sake of time, come back and make custom implementation
def add_mask_to_plot(ax, mask, saturation_outside=0.0, contour_color="red", contour_width=1.5):
    """
    Desaturates an existing imshow plot on `ax` outside of the boolean `mask`
    and draws a crisp contour outline around the mask boundary.
    
    Parameters:
    - ax: Matplotlib Axes containing an existing image
    - mask: 2D boolean array (True = keep color, False = desaturate)
    - saturation_outside: 0.0 for complete grayscale, 1.0 for original color
    - contour_color: Color of the mask outline (set to None to disable)
    - contour_width: Line width of the mask outline
    """
    if not ax.images:
        raise ValueError("No image found on `ax`. Plot your base image before calling this function.")
    
    # Grab the most recently plotted image on the axes
    im = ax.images[-1]
    
    # Convert the image's current data and colormap into an RGBA array (H x W x 4)
    rgba = im.to_rgba(im.get_array(), norm=True)
    
    # Ensure mask is a boolean array
    mask = np.asarray(mask, dtype=bool)
    outside = ~mask
    
    # Calculate perceptual grayscale luminance for pixels outside the mask
    gray = (
        0.299 * rgba[outside, 0] +
        0.587 * rgba[outside, 1] +
        0.114 * rgba[outside, 2]
    )[:, np.newaxis]
    
    # Blend original RGB with grayscale based on saturation_outside
    rgba[outside, :3] = (
        saturation_outside * rgba[outside, :3] +
        (1.0 - saturation_outside) * gray
    )
    
    # Update the existing image in-place
    im.set_data(rgba)
    
    # Draw a crisp contour outline along the 0.5 boundary of the boolean mask
    if contour_color is not None:
        ax.contour(
            mask.astype(float),
            levels=[0.5],
            colors=contour_color,
            linewidths=contour_width,
            extent=im.get_extent(),
            origin=im.origin
        )

#this method has a known error for parsing answer keys, however it is non fatal.
# this method is not being used now in a way that breaks anything so it is not being fixed urgently
def add_contours_to_plot(ax, contours, color='cyan'):
    for contour in contours:
        contour = contour.squeeze()
        ax.plot(contour[:, 0], contour[:, 1], color=color, linewidth=2)

#####################################
# FULL GRAPHING UTILITIES
#####################################

def plot_height(image_path, out_path):
    #graph setup.
    image = cv2.imread(str(image_path))
    graph_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    W,H = graph_rgb.shape[1], graph_rgb.shape[0]

    fig = plt.figure(figsize=(W/500,H/500))
    ax = fig.add_axes([0, 0, 1, 1])

    ax.imshow(graph_rgb)

    color = color_pallet[0]

    try:
        reference_tags = scanner_util.scan_reference_tags(image) #find tags in image
        result = plant_finder.find_plants(image_path) #find plant matter

        tag_id = None
        estimated_height = None

        #plot tags or not.
        if len(reference_tags) != 0: #tag present
            reference_tag = reference_tags[0]
            tag_id = int(reference_tag['data'])
            add_tag(ax,reference_tag)

        if len(reference_tags) != 0 and cv2.countNonZero(result) != 0:
            view_response = height_request.estimate_heights_reference_tag(image_path, result, reference_tag)
            estimated_height = float(view_response[0]["estimated_height"])

        if cv2.countNonZero(result) != 0:
            add_mask_to_plot(ax, result)

    except Exception as e:
        print(f"\033[91mError occurred while plotting height: {e}\033[00m")
        tag_id = None
        estimated_height = None
        
    #graph styling and output
    plt.axis('off')
    props = dict(boxstyle='round', facecolor='white', alpha=0.75)
    if estimated_height is not None:
        ax.text(0.05, 0.95, f"Estimated Height: {round(estimated_height*100,1)}cm", transform=ax.transAxes, fontsize=14, verticalalignment='top', bbox =props)

    #ax.plot([], [], color=color, label=
     #       f"Estimated Height: {round(estimated_height*100,2)}cm \n")
    
    #ax.axis('on')
    #ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05),ncol=1)
    
    plt.savefig(str(out_path), bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    #returns for database entries.
    return (tag_id, estimated_height, out_path)