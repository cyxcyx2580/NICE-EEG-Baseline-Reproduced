import os
import mne
import numpy as np
from sklearn.utils import shuffle
import gc  # 引入垃圾回收模块


def epoching(args, data_part, seed):
    """This function first converts the EEG data to MNE raw format, and
    performs channel selection, epoching, baseline correction and frequency
    downsampling. Then, it sorts the EEG data of each session according to the
    image conditions.
    """
    chan_order = ['Fp1', 'Fp2', 'AF7', 'AF3', 'AFz', 'AF4', 'AF8', 'F7', 'F5', 'F3',
                  'F1', 'F2', 'F4', 'F6', 'F8', 'FT9', 'FT7', 'FC5', 'FC3', 'FC1',
                  'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10', 'T7', 'C5', 'C3', 'C1',
                  'Cz', 'C2', 'C4', 'C6', 'T8', 'TP9', 'TP7', 'CP5', 'CP3', 'CP1',
                  'CPz', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10', 'P7', 'P5', 'P3', 'P1',
                  'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8',
                  'O1', 'Oz', 'O2']

    ### Loop across data collection sessions ###
    epoched_data = []
    img_conditions = []
    for s in range(args.n_ses):

        ### Load the EEG data and convert it to MNE raw format ###
        eeg_dir = os.path.join('Raw_data', 'sub-' +
                               format(args.sub, '02'), 'ses-' + format(s + 1, '02'), 'raw_eeg_' +
                               data_part + '.npy')
        eeg_data = np.load(os.path.join(args.project_dir, eeg_dir),
                           allow_pickle=True).item()
        ch_names = eeg_data['ch_names']
        sfreq = eeg_data['sfreq']
        ch_types = eeg_data['ch_types']
        eeg_data = eeg_data['raw_eeg_data']
        # Convert to MNE raw format
        info = mne.create_info(ch_names, sfreq, ch_types)
        raw = mne.io.RawArray(eeg_data, info)
        del eeg_data
        gc.collect()

        ### Get events, drop unused channels and reject target trials ###
        events = mne.find_events(raw, stim_channel='stim')

        # * chose all channels
        raw.pick_channels(chan_order, ordered=True)
        # Reject the target trials (event 99999)
        idx_target = np.where(events[:, 2] == 99999)[0]
        events = np.delete(events, idx_target, 0)

        # =========================================================
        # 【优化：提前降采样以减少内存占用】
        # 在切片前，连同 raw 数据和 events 的时间戳一起降到 250Hz。
        # 这会将所需内存从 ~9.4 GB 直接压缩到 ~2.3 GB！
        # =========================================================
        if args.sfreq < raw.info['sfreq']:
            raw, events = raw.resample(args.sfreq, events=events)

        ### Epoching, baseline correction and resampling ###
        # 因为数据量已经变小了 4 倍，我们放心地设置 preload=True
        epochs = mne.Epochs(raw, events, tmin=-.2, tmax=1.0, baseline=(None, 0),
                            preload=True)

        del raw
        gc.collect()

        ch_names = epochs.info['ch_names']
        times = epochs.times

        ### Sort the data ###
        data = epochs.get_data()
        events = epochs.events[:, 2]
        img_cond = np.unique(events)
        del epochs
        gc.collect()

        # Select only a maximum number of EEG repetitions
        if data_part == 'test':
            max_rep = 20
        else:
            max_rep = 2
        # Sorted data matrix of shape:
        # Image conditions × EEG repetitions × EEG channels × EEG time points
        sorted_data = np.zeros((len(img_cond), max_rep, data.shape[1],
                                data.shape[2]))
        for i in range(len(img_cond)):
            # Find the indices of the selected image condition
            idx = np.where(events == img_cond[i])[0]
            # Randomly select only the max number of EEG repetitions
            idx = shuffle(idx, random_state=seed, n_samples=max_rep)
            sorted_data[i] = data[idx]
        del data
        gc.collect()

        epoched_data.append(sorted_data[:, :, :, 50:])
        img_conditions.append(img_cond)
        del sorted_data
        gc.collect()

    ### Output ###
    return epoched_data, img_conditions, ch_names, times


def mvnn(args, epoched_test, epoched_train):
    """Compute the covariance matrices of the EEG data (calculated for each
    time-point or epoch/repetitions of each image condition), and then average
    them across image conditions and data partitions. The inverse of the
    resulting averaged covariance matrix is used to whiten the EEG data
    (independently for each session).
    """
    from tqdm import tqdm
    from sklearn.discriminant_analysis import _cov
    import scipy

    ### Loop across data collection sessions ###
    whitened_test = []
    whitened_train = []
    for s in range(args.n_ses):
        session_data = [epoched_test[s], epoched_train[s]]

        ### Compute the covariance matrices ###
        # Data partitions covariance matrix of shape:
        # Data partitions × EEG channels × EEG channels
        sigma_part = np.empty((len(session_data), session_data[0].shape[2],
                               session_data[0].shape[2]))
        for p in range(sigma_part.shape[0]):
            # Image conditions covariance matrix of shape:
            # Image conditions × EEG channels × EEG channels
            sigma_cond = np.empty((session_data[p].shape[0],
                                   session_data[0].shape[2], session_data[0].shape[2]))
            for i in tqdm(range(session_data[p].shape[0])):
                cond_data = session_data[p][i]
                # Compute covariace matrices at each time point, and then
                # average across time points
                if args.mvnn_dim == "time":
                    sigma_cond[i] = np.mean([_cov(cond_data[:, :, t],
                                                  shrinkage='auto') for t in range(cond_data.shape[2])],
                                            axis=0)
                # Compute covariace matrices at each epoch (EEG repetition),
                # and then average across epochs/repetitions
                elif args.mvnn_dim == "epochs":
                    sigma_cond[i] = np.mean([_cov(np.transpose(cond_data[e]),
                                                  shrinkage='auto') for e in range(cond_data.shape[0])],
                                            axis=0)
            # Average the covariance matrices across image conditions
            sigma_part[p] = sigma_cond.mean(axis=0)

        # ? It seems not fair to use test data for mvnn, so we change to just use training data
        sigma_tot = sigma_part[1]
        # Compute the inverse of the covariance matrix
        sigma_inv = scipy.linalg.fractional_matrix_power(sigma_tot, -0.5)

        ### Whiten the data ###
        whitened_test.append(np.reshape((np.reshape(session_data[0], (-1,
                                                                      session_data[0].shape[2],
                                                                      session_data[0].shape[3])).swapaxes(1, 2)
                                         @ sigma_inv).swapaxes(1, 2), session_data[0].shape))
        whitened_train.append(np.reshape((np.reshape(session_data[1], (-1,
                                                                       session_data[1].shape[2],
                                                                       session_data[1].shape[3])).swapaxes(1, 2)
                                          @ sigma_inv).swapaxes(1, 2), session_data[1].shape))

    ### Output ###
    return whitened_test, whitened_train


def save_prepr(args, whitened_test, whitened_train, img_conditions_train,
               ch_names, times, seed):
    """Merge the EEG data of all sessions together, shuffle the EEG repetitions
    across sessions and reshaping the data to the format:
    Image conditions × EGG repetitions × EEG channels × EEG time points.
    Then, the data of both test and training EEG partitions is saved.
    """
    import pickle

    ### Merge and save the test data ###
    for s in range(args.n_ses):
        if s == 0:
            merged_test = whitened_test[s]
        else:
            merged_test = np.append(merged_test, whitened_test[s], 1)
    del whitened_test
    # Shuffle the repetitions of different sessions
    idx = shuffle(np.arange(0, merged_test.shape[1]), random_state=seed)
    merged_test = merged_test[:, idx]
    # Insert the data into a dictionary
    test_dict = {
        'preprocessed_eeg_data': merged_test,
        'ch_names': ch_names,
        'times': times
    }
    del merged_test
    # Saving directories
    save_dir = os.path.join(args.project_dir,
                            'Preprocessed_data_250Hz', 'sub-' + format(args.sub, '02'))
    file_name_test = 'preprocessed_eeg_test.npy'
    file_name_train = 'preprocessed_eeg_training.npy'
    # Create the directory if not existing and save the data
    if os.path.isdir(save_dir) == False:
        os.makedirs(save_dir)
    save_pic = open(os.path.join(save_dir, file_name_test), 'wb')
    pickle.dump(test_dict, save_pic, protocol=4)
    save_pic.close()
    del test_dict

    ### Merge and save the training data ###
    # First, collect all data and conditions from all sessions
    all_white_data = []
    all_img_cond = []
    for s in range(args.n_ses):
        all_white_data.append(whitened_train[s])
        all_img_cond.append(img_conditions_train[s])
    del whitened_train, img_conditions_train
    gc.collect()

    # Concatenate along axis 0 (image conditions)
    white_data = np.concatenate(all_white_data, axis=0)
    img_cond = np.concatenate(all_img_cond, axis=0)
    del all_white_data, all_img_cond
    gc.collect()

    # =========================================================================
    # 【修复拼接Bug】：动态计算最小重复次数，截断多余数据，保证张量尺寸规整
    # =========================================================================
    unique_conds = np.unique(img_cond)

    # 1. 找出所有类别中，重复次数最少的那个值（避免硬编码 8 导致数据越界报错）
    min_rep = np.inf
    for cond in unique_conds:
        idx = np.where(img_cond == cond)[0]
        # 计算当前类别下总共提取到了多少次重复数据
        reps = sum([white_data[j].shape[0] for j in idx])
        if reps < min_rep:
            min_rep = reps

    # 如果存在严重缺失导致极低的值，加一个保险回退
    if min_rep == np.inf or min_rep == 0:
        min_rep = 8

    merged_train_list = []

    # 2. 将数据填入列表，同时对超出的重复次数进行截断
    for cond in unique_conds:
        # 找出当前条件的所有索引
        idx = np.where(img_cond == cond)[0]
        # 把该条件下的矩阵拼接起来
        cond_data_list = [white_data[j] for j in idx]
        ordered_data = np.concatenate(cond_data_list, axis=0)

        # 核心修复：只取前 min_rep 个样本，保证所有类别的重复次数完全一致
        merged_train_list.append(ordered_data[:min_rep])

        del cond_data_list, ordered_data

    # 3. 将对齐后的列表堆叠成完美的 Numpy Tensor
    merged_train = np.stack(merged_train_list, axis=0)

    del white_data, img_cond, merged_train_list
    gc.collect()

    # Shuffle the repetitions of different sessions
    idx = shuffle(np.arange(0, merged_train.shape[1]), random_state=seed)
    merged_train = merged_train[:, idx]

    # Insert the data into a dictionary
    train_dict = {
        'preprocessed_eeg_data': merged_train,
        'ch_names': ch_names,
        'times': times
    }
    del merged_train
    gc.collect()

    # Create the directory if not existing and save the data
    if os.path.isdir(save_dir) == False:
        os.makedirs(save_dir)
    save_pic = open(os.path.join(save_dir, file_name_train), 'wb')
    pickle.dump(train_dict, save_pic, protocol=4)
    save_pic.close()
    del train_dict
    gc.collect()