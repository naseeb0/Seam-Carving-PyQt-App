import numpy as np
import cv2
from numba import jit, prange
from scipy import ndimage as ndi

# Constants
ENERGY_MASK_CONST = 100000.0
MASK_THRESHOLD = 10




@jit(nopython=True, cache=True)
def _forward_energy_jit(gray):
    """
    Forward energy algorithm from "Improved Seam Carving for Video Retargeting"
    by Rubinstein, Shamir, Avidan.
    
    Forward energy considers the cost of new edges created by seam removal,
    producing better results than simple gradient magnitude.
    
    Note: DP part must remain sequential (row i depends on row i-1)
    """
    h, w = gray.shape
    energy = np.zeros((h, w), dtype=np.float64)
    m = np.zeros((h, w), dtype=np.float64)
    
    # Pre-compute costs for all pixels (can be done in parallel conceptually)
    cU_arr = np.zeros((h, w), dtype=np.float64)
    cL_arr = np.zeros((h, w), dtype=np.float64)
    cR_arr = np.zeros((h, w), dtype=np.float64)
    
    for i in range(h):
        for j in range(w):
            u = gray[i-1, j] if i > 0 else gray[i, j]
            l = gray[i, j-1] if j > 0 else gray[i, j]
            r = gray[i, j+1] if j < w-1 else gray[i, j]
            
            cU_arr[i, j] = abs(r - l)
            cL_arr[i, j] = abs(u - l) + cU_arr[i, j]
            cR_arr[i, j] = abs(u - r) + cU_arr[i, j]
    
    # DP must be sequential (each row depends on previous)
    for i in range(1, h):
        for j in range(w):
            mU = m[i-1, j]
            mL = m[i-1, j-1] if j > 0 else 1e18
            mR = m[i-1, j+1] if j < w-1 else 1e18
            
            cU = cU_arr[i, j]
            cL = cL_arr[i, j]
            cR = cR_arr[i, j]
            
            cost_U = mU + cU
            cost_L = mL + cL
            cost_R = mR + cR
            
            if cost_U <= cost_L and cost_U <= cost_R:
                m[i, j] = cost_U
                energy[i, j] = cU
            elif cost_L <= cost_R:
                m[i, j] = cost_L
                energy[i, j] = cL
            else:
                m[i, j] = cost_R
                energy[i, j] = cR
    
    return energy, m


@jit(nopython=True, cache=True)
def _apply_masks(M, protection_mask, removal_mask):
    """Apply masks to energy matrix."""
    h, w = M.shape
    
    # Apply protection mask (high positive energy - seams avoid)
    if protection_mask is not None:
        for i in range(h):
            for j in range(w):
                if protection_mask[i, j] > MASK_THRESHOLD:
                    M[i, j] = ENERGY_MASK_CONST
    
    # Apply removal mask (very negative energy - seams attracted)
    # Priority: removal > protection
    if removal_mask is not None:
        for i in range(h):
            for j in range(w):
                if removal_mask[i, j] > MASK_THRESHOLD:
                    M[i, j] = -ENERGY_MASK_CONST * 1000  # More aggressive
    
    return M


@jit(nopython=True, cache=True)
def _compute_dp_matrix(energy, protection_mask, removal_mask):
    """
    Compute DP matrix for seam finding with optional masks.
    Returns the cumulative energy matrix and backtrack pointers.
    
    Note: DP is inherently sequential, cannot be parallelized.
    """
    h, w = energy.shape
    M = energy.copy()
    
    # Apply masks
    M = _apply_masks(M, protection_mask, removal_mask)
    
    backtrack = np.zeros((h, w), dtype=np.int32)
    
    # Dynamic programming (sequential - each row depends on previous)
    for i in range(1, h):
        for j in range(w):
            if j == 0:
                if M[i-1, j] <= M[i-1, j+1]:
                    backtrack[i, j] = j
                    M[i, j] += M[i-1, j]
                else:
                    backtrack[i, j] = j + 1
                    M[i, j] += M[i-1, j+1]
            elif j == w - 1:
                if M[i-1, j-1] <= M[i-1, j]:
                    backtrack[i, j] = j - 1
                    M[i, j] += M[i-1, j-1]
                else:
                    backtrack[i, j] = j
                    M[i, j] += M[i-1, j]
            else:
                left = M[i-1, j-1]
                up = M[i-1, j]
                right = M[i-1, j+1]
                
                if left <= up and left <= right:
                    backtrack[i, j] = j - 1
                    M[i, j] += left
                elif up <= right:
                    backtrack[i, j] = j
                    M[i, j] += up
                else:
                    backtrack[i, j] = j + 1
                    M[i, j] += right
    
    return M, backtrack


@jit(nopython=True, cache=True)
def _backtrack_seam(M, backtrack):
    """Backtrack to find the minimum seam path."""
    h, w = M.shape
    seam = np.zeros(h, dtype=np.int32)
    
    # Find minimum in last row
    seam[h-1] = np.argmin(M[h-1])
    
    # Backtrack (sequential)
    for i in range(h-2, -1, -1):
        seam[i] = backtrack[i+1, seam[i+1]]
    
    return seam


@jit(nopython=True, parallel=True, cache=True)
def _remove_seam_color(image, seam):
    """Remove a vertical seam from a color image (parallel across rows)."""
    h, w, c = image.shape
    output = np.zeros((h, w-1, c), dtype=image.dtype)
    
    for i in prange(h):
        col = seam[i]
        for ch in range(c):
            for j in range(col):
                output[i, j, ch] = image[i, j, ch]
            for j in range(col + 1, w):
                output[i, j - 1, ch] = image[i, j, ch]
    
    return output


@jit(nopython=True, parallel=True, cache=True)
def _remove_seam_gray(image, seam):
    """Remove a vertical seam from a grayscale image (parallel across rows)."""
    h, w = image.shape
    output = np.zeros((h, w-1), dtype=image.dtype)
    
    for i in prange(h):
        col = seam[i]
        for j in range(col):
            output[i, j] = image[i, j]
        for j in range(col + 1, w):
            output[i, j - 1] = image[i, j]
    
    return output


@jit(nopython=True, parallel=True, cache=True)
def _add_seam_color(image, seam):
    """
    Add a vertical seam to a color image by averaging neighbors (parallel).
    This produces smoother results than simple duplication.
    """
    h, w, c = image.shape
    output = np.zeros((h, w+1, c), dtype=image.dtype)
    
    for i in prange(h):
        col = seam[i]
        if col < 0:
            col = 0
        if col > w - 1:
            col = w - 1
        
        for ch in range(c):
            # Copy pixels before seam
            for j in range(col):
                output[i, j, ch] = image[i, j, ch]
            
            # Insert new pixel (average of neighbors or duplicate)
            if col == 0:
                output[i, 0, ch] = image[i, 0, ch]
                if w > 1:
                    output[i, 1, ch] = (image[i, 0, ch] + image[i, 1, ch]) // 2
                else:
                    output[i, 1, ch] = image[i, 0, ch]
            else:
                output[i, col, ch] = (image[i, col-1, ch] + image[i, col, ch]) // 2
            
            # Copy pixels after seam (shifted by 1)
            for j in range(col, w):
                output[i, j+1, ch] = image[i, j, ch]
    
    return output


@jit(nopython=True, parallel=True, cache=True)
def _add_seam_gray(image, seam):
    """Add a vertical seam to a grayscale image (parallel across rows)."""
    h, w = image.shape
    output = np.zeros((h, w+1), dtype=image.dtype)
    
    for i in prange(h):
        col = seam[i]
        if col < 0:
            col = 0
        if col > w - 1:
            col = w - 1
        
        # Copy pixels before seam
        for j in range(col):
            output[i, j] = image[i, j]
        
        # Insert new pixel
        if col == 0:
            output[i, 0] = image[i, 0]
            if w > 1:
                output[i, 1] = (image[i, 0] + image[i, 1]) // 2
            else:
                output[i, 1] = image[i, 0]
        else:
            output[i, col] = (image[i, col-1] + image[i, col]) // 2
        
        # Copy pixels after seam (shifted by 1)
        for j in range(col, w):
            output[i, j+1] = image[i, j]
    
    return output


########################################
# MAIN SEAM CARVING CLASS
########################################

class SeamCarving:
    # Option to use forward energy (better results) or backward (faster)
    USE_FORWARD_ENERGY = True
    
    @staticmethod
    def compute_energy(image, use_forward=None):
        """
        Compute energy map.
        - Forward energy: Better quality, considers new edge costs
        - Backward energy: Faster, simple gradient magnitude
        """
        if use_forward is None:
            use_forward = SeamCarving.USE_FORWARD_ENERGY
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64)
        else:
            gray = image.astype(np.float64)
        
        if use_forward:
            energy, _ = _forward_energy_jit(gray)
            return energy
        else:
            # Backward energy: simple gradient magnitude
            xgrad = ndi.convolve1d(gray, np.array([1, 0, -1]), axis=1, mode='wrap')
            ygrad = ndi.convolve1d(gray, np.array([1, 0, -1]), axis=0, mode='wrap')
            return np.sqrt(xgrad**2 + ygrad**2)
    
    @staticmethod
    def find_vertical_seam(energy, protection_mask=None, removal_mask=None):
        """Find vertical seam with minimum energy using JIT-optimized DP."""
        # Ensure contiguous arrays for numba
        energy = np.ascontiguousarray(energy.astype(np.float64))
        
        if protection_mask is not None:
            protection_mask = np.ascontiguousarray(protection_mask.astype(np.float64))
        if removal_mask is not None:
            removal_mask = np.ascontiguousarray(removal_mask.astype(np.float64))
        
        M, backtrack = _compute_dp_matrix(energy, protection_mask, removal_mask)
        seam = _backtrack_seam(M, backtrack)
        
        return seam
    
    @staticmethod
    def remove_vertical_seam(image, seam):
        """Remove a vertical seam from image using JIT-optimized code."""
        image = np.ascontiguousarray(image)
        seam = np.ascontiguousarray(seam.astype(np.int32))
        
        if len(image.shape) == 3:
            return _remove_seam_color(image, seam)
        else:
            return _remove_seam_gray(image, seam)
    
    @staticmethod
    def insert_vertical_seam(image, seam):
        """Insert a vertical seam into image by averaging neighbors."""
        image = np.ascontiguousarray(image)
        seam = np.ascontiguousarray(seam.astype(np.int32))
        
        if len(image.shape) == 3:
            return _add_seam_color(image, seam)
        else:
            return _add_seam_gray(image, seam)
    
    @staticmethod
    def remove_horizontal_seam(image, seam):
        """Remove a horizontal seam from image (by rotating)."""
        rotated = np.rot90(image, 1)
        result = SeamCarving.remove_vertical_seam(rotated, seam)
        return np.rot90(result, -1)
    
    @staticmethod
    def insert_horizontal_seam(image, seam):
        """Insert a horizontal seam into image (by rotating)."""
        rotated = np.rot90(image, 1)
        result = SeamCarving.insert_vertical_seam(rotated, seam)
        return np.rot90(result, -1)
    
    @staticmethod
    def find_horizontal_seam(energy, protection_mask=None, removal_mask=None):
        """Find horizontal seam by rotating."""
        rotated = np.rot90(energy, 1)
        rot_prot = np.rot90(protection_mask, 1) if protection_mask is not None else None
        rot_rem = np.rot90(removal_mask, 1) if removal_mask is not None else None
        seam = SeamCarving.find_vertical_seam(rotated, rot_prot, rot_rem)
        return seam
    
    @staticmethod
    def seams_removal(image, num_remove, protection_mask=None, progress_callback=None):
        """Remove multiple vertical seams."""
        result = image.copy()
        mask_copy = protection_mask.copy() if protection_mask is not None else None
        
        for i in range(num_remove):
            energy = SeamCarving.compute_energy(result)
            seam = SeamCarving.find_vertical_seam(energy, mask_copy, None)
            result = SeamCarving.remove_vertical_seam(result, seam)
            
            # Update mask
            if mask_copy is not None:
                mask_copy = SeamCarving.remove_vertical_seam(
                    mask_copy.astype(np.uint8), seam
                ).astype(mask_copy.dtype)
            
            if progress_callback and i % 5 == 0:
                progress_callback(int((i + 1) / num_remove * 100))
        
        return result, mask_copy
    
    @staticmethod
    def seams_insertion(image, num_add, protection_mask=None, progress_callback=None):
        """
        Insert multiple seams using the improved algorithm:
        1. Find all K seams on the original image
        2. Insert them in reverse order, updating indices
        
        This prevents inserting the same seam repeatedly.
        """
        # Phase 1: Find all seams we need to add (on a temp copy)
        seams_record = []
        temp_im = image.copy()
        temp_mask = protection_mask.copy() if protection_mask is not None else None
        
        for i in range(num_add):
            energy = SeamCarving.compute_energy(temp_im)
            seam = SeamCarving.find_vertical_seam(energy, temp_mask, None)
            seams_record.append(seam.copy())
            
            # Remove seam from temp image (to find next seam)
            temp_im = SeamCarving.remove_vertical_seam(temp_im, seam)
            if temp_mask is not None:
                temp_mask = SeamCarving.remove_vertical_seam(
                    temp_mask.astype(np.uint8), seam
                ).astype(temp_mask.dtype)
            
            if progress_callback and i % 5 == 0:
                progress_callback(int((i + 1) / num_add * 50))  # First 50%
        
        # Phase 2: Insert seams in reverse order
        seams_record.reverse()
        result = image.copy()
        mask_result = protection_mask.copy() if protection_mask is not None else None
        
        for i, seam in enumerate(seams_record):
            result = SeamCarving.insert_vertical_seam(result, seam)
            if mask_result is not None:
                mask_result = SeamCarving.insert_vertical_seam(
                    mask_result.astype(np.uint8), seam
                ).astype(mask_result.dtype)
            
            # Update remaining seam indices (shift by 2 where seam was inserted)
            for j in range(i + 1, len(seams_record)):
                seams_record[j] = np.where(
                    seams_record[j] >= seam,
                    seams_record[j] + 2,
                    seams_record[j]
                )
            
            if progress_callback:
                progress_callback(50 + int((i + 1) / len(seams_record) * 50))  # Last 50%
        
        return result, mask_result
    
    @staticmethod
    def resize_width(image, new_width, protection_mask=None, progress_callback=None):
        """Resize image width using seam carving (supports both expansion and reduction)."""
        if new_width <= 0:
            return image.copy()
        
        current_width = image.shape[1]
        
        if new_width == current_width:
            return image.copy()
        
        if new_width < current_width:
            # Reduction
            num_remove = current_width - new_width
            result, _ = SeamCarving.seams_removal(image, num_remove, protection_mask, progress_callback)
        else:
            # Expansion
            num_add = new_width - current_width
            result, _ = SeamCarving.seams_insertion(image, num_add, protection_mask, progress_callback)
        
        if progress_callback:
            progress_callback(100)
        
        return result
    
    @staticmethod
    def resize_height(image, new_height, protection_mask=None, progress_callback=None):
        """Resize image height using seam carving (supports both expansion and reduction)."""
        if new_height <= 0:
            return image.copy()
        
        current_height = image.shape[0]
        
        if new_height == current_height:
            return image.copy()
        
        # Rotate, resize width, rotate back
        rotated = np.rot90(image, 1)
        rot_mask = np.rot90(protection_mask, 1) if protection_mask is not None else None
        
        if new_height < current_height:
            num_remove = current_height - new_height
            result, _ = SeamCarving.seams_removal(rotated, num_remove, rot_mask, progress_callback)
        else:
            num_add = new_height - current_height
            result, _ = SeamCarving.seams_insertion(rotated, num_add, rot_mask, progress_callback)
        
        if progress_callback:
            progress_callback(100)
        
        return np.rot90(result, -1)
    
    @staticmethod
    def remove_object(image, mask, protection_mask=None, progress_callback=None):
        """
        Remove object marked by mask using seam carving (OPTIMIZED).
        Uses JIT-compiled functions for speed.
        """
        if mask is None or mask.shape[:2] != image.shape[:2]:
            return image.copy()
        
        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        
        result = image.copy()
        removal_mask = mask.copy().astype(np.float64)
        
        original_width = result.shape[1]
        seam_count = 0
        
        # Count masked columns for progress
        initial_mask_cols = np.sum(np.any(removal_mask > MASK_THRESHOLD, axis=0))
        max_seams = int(initial_mask_cols * 1.3)  # 30% buffer
        
        if progress_callback:
            progress_callback(5)
        
        # Remove seams through masked area
        while np.any(removal_mask > MASK_THRESHOLD) and seam_count < max_seams and result.shape[1] > 20:
            # Compute energy using optimized function
            energy = SeamCarving.compute_energy(result, use_forward=False)  # Use faster backward energy
            
            # Apply mask DIRECTLY to energy (very negative = seam goes here)
            energy[removal_mask > MASK_THRESHOLD] = -1e8
            
            # Find seam using optimized JIT function (no mask parameter - we already applied it)
            energy = np.ascontiguousarray(energy.astype(np.float64))
            M, backtrack = _compute_dp_matrix(energy, None, None)  # Masks already applied
            seam = _backtrack_seam(M, backtrack)
            
            # Remove seam using optimized JIT function
            result = SeamCarving.remove_vertical_seam(result, seam)
            removal_mask = _remove_seam_gray(
                np.ascontiguousarray(removal_mask.astype(np.uint8)), 
                seam
            ).astype(np.float64)
            
            seam_count += 1
            if progress_callback and seam_count % 3 == 0:
                progress_callback(min(5 + int(seam_count / max(max_seams, 1) * 70), 75))
        
        if progress_callback:
            progress_callback(80)
        
        # Restore original width using optimized insertion
        num_restore = original_width - result.shape[1]
        if num_restore > 0:
            result, _ = SeamCarving.seams_insertion(
                result, num_restore, None,
                lambda p: progress_callback(80 + int(p * 0.2)) if progress_callback else None
            )
        
        if progress_callback:
            progress_callback(100)
        
        return result
    
    @staticmethod
    def visualize_seams(image, num_seams=10):
        """Visualize multiple seams on the image."""
        display = image.copy()
        energy = SeamCarving.compute_energy(image)
        temp_energy = energy.copy()
        
        colors = [
            [255, 0, 0],    # Red
            [0, 255, 0],    # Green
            [0, 0, 255],    # Blue
            [255, 255, 0],  # Yellow
            [255, 0, 255],  # Magenta
            [0, 255, 255],  # Cyan
            [255, 128, 0],  # Orange
            [128, 0, 255],  # Purple
            [0, 255, 128],  # Spring Green
            [255, 128, 128] # Light Red
        ]
        
        for s in range(num_seams):
            seam = SeamCarving.find_vertical_seam(temp_energy)
            color = colors[s % len(colors)]
            
            rows = np.arange(len(seam))
            
            # Draw main seam
            display[rows, seam] = color
            
            # Draw thicker seam
            valid_left = seam > 0
            display[rows[valid_left], seam[valid_left] - 1] = color
            
            valid_right = seam < display.shape[1] - 1
            display[rows[valid_right], seam[valid_right] + 1] = color
            
            # Mark seam as used
            temp_energy[rows, seam] = np.inf
        
        return display
    
    @staticmethod
    def get_energy_visualization(image):
        """Get a colored visualization of the energy map."""
        energy = SeamCarving.compute_energy(image)
        
        energy_normalized = cv2.normalize(energy, None, 0, 255, cv2.NORM_MINMAX)
        energy_uint8 = energy_normalized.astype(np.uint8)
        
        # Convert to RGB grayscale (3 channels for display compatibility)
        energy_gray = cv2.cvtColor(energy_uint8, cv2.COLOR_GRAY2RGB)
        
        return energy_gray
    
    @staticmethod
    def get_combined_visualization(image, num_seams=15):
        """Get combined energy map with seams overlay (grayscale)."""
        energy = SeamCarving.compute_energy(image)
        energy_normalized = cv2.normalize(energy, None, 0, 255, cv2.NORM_MINMAX)
        energy_uint8 = energy_normalized.astype(np.uint8)
        
        # Grayscale energy map (3 channels for display)
        energy_gray = cv2.cvtColor(energy_uint8, cv2.COLOR_GRAY2RGB)
        
        temp_energy = energy.copy()
        h, w = temp_energy.shape
        
        # Block width - smaller to show more seams naturally
        block_width = max(w // (num_seams * 2), 5)
        
        for s in range(num_seams):
            seam = SeamCarving.find_vertical_seam(temp_energy)
            rows = np.arange(len(seam))
            
            # Draw seams in red for visibility on grayscale
            energy_gray[rows, seam] = [255, 0, 0]
            
            valid_left = seam > 0
            energy_gray[rows[valid_left], seam[valid_left] - 1] = [255, 100, 100]
            
            # Block out a WIDER area around the seam to force next seam elsewhere
            for i, col in enumerate(seam):
                left = max(0, col - block_width)
                right = min(w, col + block_width)
                temp_energy[i, left:right] = np.inf
        
        return energy_gray
