from segment_iphone_ph import * 
from parse_pssession import * 
from segment_localization import align_stack
if __name__ == '__main__':
    #* PARAMETERS ============
    #* paths 
    base_dir= '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/1V-1V/'
    movie_path = base_dir + "1V-1V.MOV"
    potentiostat_path = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Raw voltage data/CurrentVTime_1v_1v.pssession'

    #* define parameters 
    target_yellow = "#A68B00"
    x_fraction = 0.5
    y_fraction = 0.26
    threshold = 7
    movie_length_sec = 26

      #* END PARAMETERS ============
    #* define output paths
    tif_path = movie_path.replace('.MOV', '.tif')
    norm_output_path = movie_path.replace('.MOV', "_norm.tif")
    dye_measurement_path = movie_path.replace('.MOV', "_overlay.mp4")
    viewfinder_mask_path = movie_path.replace('.MOV', "_viewfinder_mask.png")
    convoluted_path = movie_path.replace('.MOV', "_convoluted.tif")
    data_output_path = movie_path.replace('.MOV', "_data.csv")
    fig_path = movie_path.replace('.MOV', "_plot.png")

    #* read in potentiostat data 
    potentiostat_data = extract_data(potentiostat_path)

    #* convert from mov to tif
    stack = convert_mov_to_tif(movie_path, tif_path)

    #* create mask of the viewer 
    viewer_mask = isolate_viewer(stack, target_yellow=target_yellow)
    view_mask(stack[0], viewer_mask, color=(0, 0, 0), alpha=0.4)
    plt.savefig(viewfinder_mask_path, dpi=300, bbox_inches='tight')
    plt.close()

    #* align images to t0 
    stack = align_stack(stack, viewer_mask)

    #* Normalize colors
    stack = normalize_color_stack(stack, viewer_mask)
    save_tif(norm_output_path, stack)

    #* apply convolution to reduce noise 
    convolved_stack = convolution(stack, viewer_mask, kernel_size=35)
    save_tif(convoluted_path, convolved_stack)
    
    #* Measure color around centroid and circle around centroid 
    dye_masks, dye_df, centroid = measure_dye_region(
        convolved_stack,
        viewer_mask,
        x_fraction=x_fraction,
        y_fraction=y_fraction,
        threshold=threshold,
        window_size=10,
        min_area=5
    )
    # Normalize area by viewfinder size
    viewer_area_px = np.count_nonzero(viewer_mask)

    dye_df["area_norm"] = dye_df["area_px"] / viewer_area_px

    dye_df = match_color_to_ph(dye_df)
    dye_df.to_csv(data_output_path, index=False)
    potentiostat_max = potentiostat_data['time_s'].max()

    #* Overlay detected region on normalized original frames
    save_dye_overlay_movie(
        stack, dye_masks, centroid,
        output_path=dye_measurement_path, fps=30, frame_step=1)

    dye_df["time_s"] = (dye_df["t"] / dye_df['t'].max()) * potentiostat_max
    dye_df['time_m'] = dye_df['time_s']/60
    potentiostat_data['time_m'] = potentiostat_data['time_s']/60

    fig, ax = plot(potentiostat_data, dye_df)
    plt.savefig(fig_path)