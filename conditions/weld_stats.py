import numpy as np
import sys

def acdc(self, current_data):   
    checkPos = np.any(current_data > 0.1)
    checkNeg = np.any(current_data < -0.1)
    self.CurrentSign.append(int(checkPos and checkNeg))
    if self.condition_dict['AON'] == 1 and len(self.CurrentSign) > 5 and sum(self.CurrentSign[-5:]) >= 1 and self.condition_dict['IMO'] == 0:
        self.condition_dict['IMO'] = 2   #AC
    elif self.condition_dict['AON'] == 1 and len(self.CurrentSign) > 5 and sum(self.CurrentSign[-5:]) < 1 and self.condition_dict['IMO'] == 0:
        self.condition_dict['IMO'] = 1   #DC

def polarity(self):   #NUR WENN DC, pos/neg relevant nach Arc On
    if self.condition_dict['AON'] == 1 and self.meanVoltage[-1] > 0.1 and self.condition_dict['POL'] == 0:
        self.condition_dict['POL'] = 1            
    elif self.condition_dict['AON'] == 1 and self.meanVoltage[-1] < 0.1 and self.condition_dict['POL'] == 0:
        self.condition_dict['POL'] = 2    



def pulsing(self, voltage_data, current_data):
    # Parameters
    eps_current = 0.025  # Threshold for detecting flat regions in current
    eps_voltage = 0.05  # Threshold for detecting flat regions in voltage
    slope_current = 0.01
    denoise_length = 30  # Length of the blur filter for smoothing
    downsampling_factor = 1  # Downsampling factor for voltage data

    # Define blur filter
    blur_filter = np.ones(denoise_length) / denoise_length

    # State 1: Listening (Buffering)
    #pulsing = 1 if np.max(self.meanCurrentAbs[-10:]) - np.min(self.meanCurrentAbs[-10:]) > 5 and self.condition_dict['IMO'] == 1 else 0
    
    #if self.condition_dict['AON'] == 1 and (self.chunks_processed - self.ASATime) > 300 and self.kmeansFlag == 0 and pulsing == 1:
    if self.condition_dict['AON'] == 1 and (self.chunks_processed - self.ASATime) > 300 and self.kmeansFlag == 0:
        # Append current_data and voltage_data to buffers
        self.PulsCurrentBuffer.extend(current_data[-1000:])
        self.PulsVoltageBuffer.extend(voltage_data[-1000:])

        # Check if buffer has enough data
        if len(self.PulsCurrentBuffer) >= 50000 and self.kmeansFlag == 0:
            # Extract the last 100000 data points
            np.set_printoptions(threshold=sys.maxsize)
            current_buffer = np.array(self.PulsCurrentBuffer[-50000:][::downsampling_factor])
            voltage_buffer = np.array(self.PulsVoltageBuffer[-50000:][::downsampling_factor])
            # Compute threshold for current
            thresh = np.mean(current_buffer)
            self.thresh = thresh  # Store thresh for running mode
            sampling_interval = 0.000025

            # Detect crossings
            above_thresh = current_buffer > self.thresh
            crossings = np.diff(above_thresh.astype(int))

            all_crossings = np.where(crossings != 0)[0] + 1  # All crossing indices

            if all_crossings.size >= 2:
                first_crossing = all_crossings[0]
                last_crossing = all_crossings[-1]

                # Trim the buffers to keep data between first and last crossing
                current_buffer = current_buffer[first_crossing:last_crossing]
                voltage_buffer = voltage_buffer[first_crossing:last_crossing]

                # Re-detect crossings on the trimmed buffer
                above_thresh = current_buffer > thresh
                crossings = np.diff(above_thresh.astype(int))
            else:
                # If less than two crossings, retain the entire buffer
                # This avoids having an incomplete pulse
                pass  # Optionally, you can decide to skip processing
            
            # Identify indices of rising and falling edges
            rising_indices = np.where(crossings == 1)[0] + 1  # Crossing from below to above threshold
            falling_indices = np.where(crossings == -1)[0] + 1  # Crossing from above to below threshold

            # Handle the case where the signal starts above threshold
            if above_thresh[0]:
                rising_indices = np.insert(rising_indices, 0, 0)

            # Handle the case where the signal ends above threshold
            if above_thresh[-1]:
                falling_indices = np.append(falling_indices, len(above_thresh) - 1)

            # Ensure rising and falling edges are paired
            min_length = min(len(rising_indices), len(falling_indices))
            rising_indices = rising_indices[:min_length]
            falling_indices = falling_indices[:min_length]
            # Calculate high durations (PT1)
            high_durations_samples = falling_indices - rising_indices
            high_durations_seconds = high_durations_samples * sampling_interval

            # Calculate low durations (PT2)
            if len(falling_indices) > 1:
                low_durations_samples = rising_indices[1:] - falling_indices[:-1]
                low_durations_seconds = low_durations_samples * sampling_interval
            else:
                low_durations_seconds = np.array([])
                
            # Compute PT1 and PT2
            PT1 = downsampling_factor*np.mean(high_durations_seconds) if len(high_durations_seconds) > 0 else 0
            PT2 = downsampling_factor*np.mean(low_durations_seconds) if len(low_durations_seconds) > 0 else 0
            #print(PT1,PT2)
            # Update condition_dict
            self.condition_dict['PT1'] = float(round(PT1, 5))
            self.condition_dict['PT2'] = float(round(PT2, 5))

            # Create mask where current data is above the threshold
            mask = current_buffer > thresh

            # Segment data into high and low pulses
            current_high = self.separate_regions(current_buffer, mask)
            current_low = self.separate_regions(current_buffer, ~mask)

            voltage_high = self.separate_regions(voltage_buffer, mask)
            voltage_low = self.separate_regions(voltage_buffer, ~mask)

            # Process current_high segments to calculate PI1
            PI1_segment = []
            for c in current_high:
                if len(c) >= denoise_length:
                    # Denoise the segment
                    c_denoised = np.convolve(c, blur_filter, 'valid')
                    # Calculate second derivative
                    c_second_derivative = np.gradient(np.gradient(c_denoised))
                    # Create mask for flat regions
                    mask_flat = np.abs(c_second_derivative) < eps_current
                    # Select plateau values
                    plateau_values = c_denoised[mask_flat]
                    if len(plateau_values) > 0:
                        PI1_segment.append(np.mean(plateau_values))
                else:
                    PI1_segment.append(np.mean(c))

            PI1 = np.mean(PI1_segment) if PI1_segment else thresh

            # Process current_low segments to calculate PI2
            PI2_segment = []
            for c in current_low:
                if len(c) >= denoise_length:
                    c_denoised = np.convolve(c, blur_filter, 'valid')
                    c_second_derivative = np.gradient(np.gradient(c_denoised))
                    mask_flat = np.abs(c_second_derivative) < eps_current
                    plateau_values = c_denoised[mask_flat]
                    if len(plateau_values) > 0:
                        PI2_segment.append(np.mean(plateau_values))
                else:
                    PI2_segment.append(np.mean(c))

            PI2 = np.mean(PI2_segment) if PI2_segment else thresh

            # Process voltage_high segments to calculate PV1
            PV1_segment = []
            for v in voltage_high:
                if len(v) >= denoise_length:
                    v_denoised = np.convolve(v, blur_filter, 'valid')
                    v_second_derivative = np.gradient(np.gradient(v_denoised))
                    mask_flat = np.abs(v_second_derivative) < eps_voltage
                    plateau_values = v_denoised[mask_flat]
                    if len(plateau_values) > 0:
                        PV1_segment.append(np.mean(plateau_values))
                else:
                    PV1_segment.append(np.mean(v))

            PV1 = np.mean(PV1_segment) if PV1_segment else 0

            # Process voltage_low segments to calculate PV2
            PV2_segment = []
            for v in voltage_low:
                if len(v) >= denoise_length:
                    v_denoised = np.convolve(v, blur_filter, 'valid')
                    v_second_derivative = np.gradient(np.gradient(v_denoised))
                    mask_flat = np.abs(v_second_derivative) < eps_voltage
                    plateau_values = v_denoised[mask_flat]
                    if len(plateau_values) > 0:
                        PV2_segment.append(np.mean(plateau_values))
                else:
                    PV2_segment.append(np.mean(v))

            PV2 = np.mean(PV2_segment) if PV2_segment else 0

            

            # Update condition_dict
            self.condition_dict['PI1'] = float(round(PI1, 2))
            self.condition_dict['PI2'] = float(round(PI2, 2))
            self.condition_dict['PV1'] = float(round(PV1, 2))
            self.condition_dict['PV2'] = float(round(PV2, 2))

            # Set flag to indicate that parameters have been computed
            self.kmeansFlag = 1

    elif self.kmeansFlag == 1:
        # State 2: Running Mode
        # Downsample the data
        current_data_downsampled = current_data[::1]
        voltage_data_downsampled = voltage_data[::1]

        # Use self.thresh to determine high or low
        above_thresh = np.array(current_data_downsampled) > self.thresh

        # Separate data into high and low based on above_thresh
        current_high = current_data_downsampled[above_thresh]
        current_low = current_data_downsampled[~above_thresh]

        voltage_high = voltage_data_downsampled[above_thresh]
        voltage_low = voltage_data_downsampled[~above_thresh]


        # Process current_high to calculate PI1
        if len(current_high) >= denoise_length:
            c_denoised = np.convolve(current_high, blur_filter, 'valid')
            c_first_derivative = np.gradient(c_denoised)
            c_second_derivative = np.gradient(c_first_derivative)
            # Create mask for flat regions based on first and second derivatives
            mask_flat = (np.abs(c_first_derivative) < slope_current) & (np.abs(c_second_derivative) < eps_current)
            plateau_values = c_denoised[mask_flat]
            PI1 = np.mean(plateau_values) if len(plateau_values) > 0 else self.condition_dict['PI1']
        else:
            PI1 = self.condition_dict['PI1']

        # Process current_low to calculate PI2
        if len(current_low) >= denoise_length:
            c_denoised = np.convolve(current_low, blur_filter, 'valid')
            c_second_derivative = np.gradient(np.gradient(c_denoised))
            mask_flat = np.abs(c_second_derivative) < eps_current
            plateau_values = c_denoised[mask_flat]
            PI2 = np.mean(plateau_values) if len(plateau_values) > 0 else self.condition_dict['PI2']
        else:
            PI2 = self.condition_dict['PI2']


        # Process voltage_high to calculate PV1
        if len(voltage_high) >= denoise_length:
            v_denoised = np.convolve(voltage_high, blur_filter, 'valid')
            v_second_derivative = np.gradient(np.gradient(v_denoised))
            mask_flat = np.abs(v_second_derivative) < eps_voltage
            plateau_values = v_denoised[mask_flat]
            PV1 = np.mean(plateau_values) if len(plateau_values) > 0 else self.condition_dict['PV1']
        else:
            PV1 = self.condition_dict['PV1']

        # Process voltage_low to calculate PV2
        if len(voltage_low) >= denoise_length:
            v_denoised = np.convolve(voltage_low, blur_filter, 'valid')
            v_second_derivative = np.gradient(np.gradient(v_denoised))
            mask_flat = np.abs(v_second_derivative) < eps_voltage
            plateau_values = v_denoised[mask_flat]
            PV2 = np.mean(plateau_values) if len(plateau_values) > 0 else self.condition_dict['PV2']
        else:
            PV2 = self.condition_dict['PV2']

        # Update condition_dict
        self.condition_dict['PI1'] = float(round(PI1, 2))
        self.condition_dict['PI2'] = float(round(PI2, 2))
        self.condition_dict['PV1'] = float(round(PV1, 2))
        self.condition_dict['PV2'] = float(round(PV2, 2))

    else:
        pass


def separate_regions(self, data_array, mask):
    m0 = np.concatenate(([False], mask, [False]))
    idx = np.flatnonzero(m0[1:] != m0[:-1])
    return [data_array[idx[i]:idx[i+1]] for i in range(0, len(idx), 2)]