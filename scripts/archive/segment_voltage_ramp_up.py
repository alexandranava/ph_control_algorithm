from segment_iphone_ph import * 
from parse_pssession import * 

if __name__ == '__main__':
    #* PARAMETERS ============
    #* paths 
    base_dir= '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Voltage ramp up/'
    movie_path = base_dir + "voltage_ramp_up.MOV"
    potentiostat_input_path = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Raw voltage data/CurrentVTime_voltage_ramp_up.pssession'

    #* define parameters 
    target_yellow = "#A68B00"
    x_fraction = 0.48
    y_fraction = 0.3
    threshold = 8
    movie_length_sec = 36

      #* END PARAMETERS ============
    #* define output paths
    potentiostat_output_path = potentiostat_input_path.replace('.pssession', '.csv')
    tif_path = movie_path.replace('.MOV', '.tif')
    norm_output_path = movie_path.replace('.MOV', "_norm.tif")
    dye_measurement_path = movie_path.replace('.MOV', "_overlay.mp4")
    viewfinder_mask_path = movie_path.replace('.MOV', "_viewfinder_mask.png")
    convoluted_path = movie_path.replace('.MOV', "_convoluted.tif")
    ph_data_output_path = movie_path.replace('.MOV', "_data.csv")
    fig_path = movie_path.replace('.MOV', "_plot.png")

    #read or create voltage df and save 
    if os.path.exists(potentiostat_output_path):
        voltage_df = pd.read_csv(potentiostat_output_path)
    if not os.path.exists(potentiostat_output_path):
        voltage_df = extract_data(potentiostat_input_path)
        voltage_df['time_m'] = voltage_df['time_s']/60
        voltage_df.to_csv(potentiostat_output_path)

    if not os.path.exists(ph_data_output_path):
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
        #save_tif(norm_output_path, stack)
        #* apply convolution to reduce noise 
        convolved_stack = convolution(stack, viewer_mask, kernel_size=5)
        save_tif(convoluted_path, convolved_stack)
        #* Measure color around centroid and circle around centroid 
        dye_masks, ph_df, centroid = measure_dye_region(
            convolved_stack,
            viewer_mask,
            x_fraction=x_fraction,
            y_fraction=y_fraction,
            threshold=threshold,
            window_size=10,
            min_area=5
        )
        #* Normalize area by viewfinder size
        viewer_area_px = np.count_nonzero(viewer_mask)
        ph_df["area_norm"] = ph_df["area_px"] / viewer_area_px
        ph_df = match_color_to_ph(ph_df)
        potentiostat_max = voltage_df['time_s'].max()
        #* Overlay detected region on normalized original frames
        save_dye_overlay_movie(
            stack, dye_masks, centroid,
            output_path=dye_measurement_path, fps=30, frame_step=1)
        ph_df["time_s"] = (ph_df["t"] / ph_df['t'].max()) * potentiostat_max
        ph_df['time_m'] = ph_df['time_s']/60
        ph_df.to_csv(ph_data_output_path, index=False)
    if os.path.exists(ph_data_output_path):
        ph_df = pd.read_csv(ph_data_output_path) 
    #print(ph_df[["R", "G", "B", "ph"]].head(100))
    fig, ax = plot(voltage_df, ph_df)
    plt.savefig(fig_path)

    plot_color_over_time(ph_df)
    plt.savefig(fig_path.replace('.png', '_color.png'))