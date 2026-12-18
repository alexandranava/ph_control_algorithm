import os 
from parse_pssession import * 
import pandas as pd 
import seaborn as sns 

if __name__ == '__main__':
    #* PARAMETERS ============
    #* paths 
    base_dir= '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Pulse/'
    movie_path = base_dir + "pulse.MOV"
    potentiostat_data_dir = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Raw voltage data/'
    save_path = potentiostat_data_dir + 'volt.pdf'

    dfs = []
    for fn in os.listdir(potentiostat_data_dir):
        if '.pssession' not in fn: 
            continue
        path = potentiostat_data_dir + fn
        df = extract_data(path)
        dfs.append(df)
        sns.lineplot(x = 'time_s', y = 'voltage_V', data = df, 
                      label = fn.replace('.pssession', ''), )
    plt.legend(fontsize = 6)
    plt.savefig(save_path)
