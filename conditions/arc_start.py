import numpy as np


def arc_start_attempt(self, voltage_buffer, chunks_processed):
"""
Arc Start Attempt algorithm:
Detects and classifies an arc start attempt as either a High-Frecuency (HF)  start or a Touch Start (TS), based on voltage levels. 
This method updates the condition dictionary `self.condition_dict` with the appropriate status flags and criteria.

Flags:
    - `self.condition_dict['ASA']`: Set to 1 when an arc ignition is detected.
    - `self.condition_dict['ASM']`: Set to 1 for High-Frequency (HF) arc start, or 2 for Touch Start (TS).

Updates:
    - `self.ASA_Criteria`: Appended with criteria values (0: no arc, 1: Touch Start, 2: HF Start)
    - `self.ASATime`: Updated with the timestamp of the first arc start attempt.

Comments:
    - Sequences are analyzed using convolution with a window size of 3, to avoid detection by outliers. In this case a filter is not used to avoid performance intensive filtering.
        Additionally, this code was developed at the beginning of the project, and we did not know about the signal quality in the ignition peak for diffent cases.
"""
    if self.condition_dict['ASA'] == 0 and self.condition_dict['AON'] == 0:
        #Define High-Frequency (HF) condition, voltage is higher than 85V then is HF arc start
        condHF = ((voltage_buffer > 85)) | ((voltage_buffer < -85))
        #Define Touch start condition, voltage between 35V and 80V then is HF arc start
        condTS = ((voltage_buffer >= 35) & (voltage_buffer <= 85)) | ((voltage_buffer <= -35) & (voltage_buffer >= -85))
        #Define the length of a sequence needed to avoid outliers
        sequence_length = 3
        #Check for consecutive True vales in in the condHF and condTS arrays
        conv_HS = np.convolve(condHF, np.ones(sequence_length, dtype=int), 'valid')
        conv_TS = np.convolve(condTS, np.ones(sequence_length, dtype=int), 'valid')
        # Check if there is a desired sequence
        isHF = np.any(conv_HS == sequence_length)
        isTS = np.any(conv_TS == sequence_length)
        #Determine if there is a valid sequence for HF or TS conditions, and append 1 or 2 to the self.ASA_Criteria list, depending on the condition met.
        if isHF:
            self.ASA_Criteria.append(2)
            if self.ASATime == 0:
                self.ASATime = chunks_processed
        elif isTS:
            self.ASA_Criteria.append(1)
            if self.ASATime == 0:
                self.ASATime = chunks_processed
        else:
            self.ASA_Criteria.append(0)
        #Check last 3 values in the self.ASA_Criteria list to determine, which conditions are met, and finally set the flags (HF or Touch)
        if 2 in self.ASA_Criteria[-3:] and self.condition_dict['AON'] == 0 and self.condition_dict['ASA'] == 0:
            self.condition_dict['ASA'] = 1
            self.condition_dict['ASM'] = 1
        elif 1 in self.ASA_Criteria[-3:] and (chunks_processed - self.ASATime >= 2) and self.condition_dict['AON'] == 0 and self.condition_dict['ASA'] == 0:
            self.condition_dict['ASA'] = 1
            self.condition_dict['ASM'] = 2



def arc_on(self):
    def arc_on(self):
"""
    Arc On Algorithm:
    Determines when the welding arc is established and sets the `Arc On` flag. 
    This algorithm uses the mean absolute voltage values to detect when the arc is established and updates the condition dictionary self.condition_dict` indicating the arc status.

Flags:
    - `self.condition_dict['AON']`: Set to 1 when the arc is established.
    - `self.condition_dict['ASF']`: Set to 0 when the arc is established, indicating the end of the startup phase.

Updates:
    - `self.ArcOnCriteria`: Appends a boolean value indicating whether the current mean absolute voltage falls within the stable arc range (3V < voltage < 35V).

Comments:
    - The arc is established when the most recent 10 entries in `self.ArcOnCriteria` are all `True`.
    - To perform the Arc On algorithm, we use a delay of 10 chunks after Arc Start Attempt. (`sum(self.ArcAttemptTrack) >= 10`). (This is used as a delay of 0.25 seconds after ASA)
"""
    Comments:
        - The arc is established when the most recent 10 entries in `self.ArcOnCriteria` are all `True`.
        - To perform the Arc On algorithm, we use a delay of 10 chunks after Arc Start Attempt. (`sum(self.ArcAttemptTrack) >= 10`). (This is used as a delay of 0.25 seconds after ASA)
    """

    #Append a boolean to the self.ArcOnCriteria list indicating whether the latest mean absolute voltage is in the desired voltage range    
    self.ArcOnCriteria.append(3 < self.meanVoltageAbs[-1] < 35)   
    #Check if the Arc On condition are met:
    if np.all(self.ArcOnCriteria[-10:]) and self.condition_dict['ASA'] == 1 and self.condition_dict['AON'] == 0 and sum(self.ArcAttemptTrack) >= 10:
        self.condition_dict['AON'] = 1
        self.condition_dict['ASF'] = 0 #Indicates the end of the startup phase



def arc_start_quality(self, voltage_data):
"""
Arc Start Quality algorithm:
This ASQ algorithm is only able to assess the quality of the arc start for High-Frecuency arc starts.
Evaluates the quality of the arc start by analysing the fluctuations immediately after the ignition peak. 
It calculates the absolute mean rolling rate of change (RoC) of the voltage after detecting the arc ignition to quantify the voltage fluctuation and qualify the arc start.

States:
We are using a state machine structure to ensure sequential execution, identifying the starting point of fluctuations and the point where calculations should be processed
    - `listening_ignition`: Detects the first ignition where voltage exceeds 85V.
    - `listening_descendingFlank`: Waits for the voltage to drop below 35V, marking the point where fluctuations started.
    - `collecting_data`: Collects voltage samples from the beginning of the fluctuation to the end, computes the absolute mean rolling rate of change (RoC), and updates the Arc Start Quality flag.

Flags:
    - `self.condition_dict['ASQ']`: Updated with the computed rolling mean rate of change of the voltage. This parameter is strongly related to the quality of the arc start. A higher RoC value indicates a bad Arc Start Quality.

Updates:
    - `self.ind_asq`: Stores the index of the first voltage point above 85V (when the ignition starts).
    - `self.voltage_below_35_time`: Stores the index of the first the voltage point below 35V after ignition.
    - `self.voltage_data_accumulated`: Accumulates voltage data that is gonna be used for the absolute mean rolling rate of change calculation.

Comments:
    - The algorithm uses the `samples_needed_for_roc` parameter to determine how many samples do we need to collect to compute the RoC.
"""

    #Convert the voltage data to a numpy array for efficient processing
    voltage_data = np.array(voltage_data)
    
# State 1: Listening for the ignition, and record the absolute index of the ignition
    if self.state == "listening_ignition":
        if np.any(voltage_data > 85):
            self.ind_asq = (self.chunks_processed-1) * len(voltage_data) + np.where(voltage_data > 85)[0][0]
            self.state = "listening_descendingFlank"
            arc_start_quality(self, voltage_data)
            return

# State 2: Listening for the descending voltage flank
    if self.state == "listening_descendingFlank":        
        print('State 1')
        below_35_indices = np.where(voltage_data < 35)[0]
        if below_35_indices.size > 0:
            print('State 2')
            #Convert relative indices to absolute indices
            valid_indices = (self.chunks_processed-1) * len(voltage_data) + below_35_indices
            #Include only indices after the ignition
            valid_indices = valid_indices[valid_indices > self.ind_asq]
            if len(valid_indices) > 0:    
                #Record first index below 35V                
                first_below_35_index = valid_indices[0]
                absolute_index = first_below_35_index
                self.voltage_below_35_time = absolute_index
                self.state = "collecting_data"
                self.voltage_data_accumulated = voltage_data[first_below_35_index:]
                #Starts accummulation data here to don't loose the point that are below 35V of this chunk (the next values are accumulated in the "collecting data" state)
                start_index = first_below_35_index - (self.chunks_processed-1) * len(voltage_data)
                self.voltage_data_accumulated = voltage_data[start_index:]

# State 3: Collecting the rest of the data that is gonna be used for the absolute rolling Rate of Change calculation
    elif self.state == "collecting_data":
        #Collects data into the self.voltage_data_accumulated list until we have the desired amount of voltage values (self.samples_needed_for_roc)
        if self.voltage_data_accumulated.size < self.samples_needed_for_roc:
            self.voltage_data_accumulated = np.append(self.voltage_data_accumulated, voltage_data)

        #Once we have enough samples collected, compute the absolute rate of change (RoC), between every voltage point, and calculate the mean of all the absolute rate of change.
        if self.voltage_data_accumulated.size >= self.samples_needed_for_roc:
            # Calculate RoC for the accumulated data
            roc_values = np.abs(np.diff(self.voltage_data_accumulated[:self.samples_needed_for_roc]))
            mean_roc = roc_values.mean()
            #Update the ASQ flag with the mean absolute rate of change, recently calculated
            self.condition_dict['ASQ'] = np.around(mean_roc, decimals=4)
            self.rate_of_change_calculated = True


def arc_touch_start_quality(self, voltage_data):
    voltage_data = np.array(voltage_data)
    # Step 2: Check conditions and update ignition voltage state
    if self.condition_dict['ASM'] == 2 and np.any(voltage_data < 5) and self.ignition_voltage_state is None:
        self.ignition_voltage_state = "Touch"
    elif np.mean(voltage_data > 5) and self.ignition_voltage_state == "Touch":
        diff_voltage_chunk = np.diff(voltage_data)
        self.start_voltage.extend(voltage_data)
        self.diff_voltage.extend(diff_voltage_chunk)
        self.analyse_counter += 1 # count 250 ms and then analyse the data.
        if self.analyse_counter == 8:
            self.ignition_voltage_state = "Analysing"  # Transition to the "Analysing" state after 10 chunks or 0.25 seconds

    if self.ignition_voltage_state == "Analysing":
        diff_voltage_array = np.array(self.diff_voltage)  # Convert the global derivative list to a NumPy array
        voltage_array = np.array(self.start_voltage) 
        threshold = 0.09  # Threshold indicating the slope limits to find starting and ending point of the plateau
        indices_above_voltage = np.where(voltage_array < 5)[0]
        indices_above_threshold = np.where(diff_voltage_array > threshold)[0]  # Find all indices where the derivative exceeds the threshold
        if len(indices_above_threshold) > 0:  # Ensure there are valid indices above the threshold
            # Step 1: Process indices to find start_index
            start_index = indices_above_voltage[-1]  # Default to the first index
            # Step 2: Find end_index based on gaps > 2000
            end_index = None
            for i in range(len(indices_above_threshold) - 1):
                if (indices_above_threshold[i + 1] - indices_above_threshold[i]) > 2000:
                    end_index = indices_above_threshold[i + 1]
                    break
            # If no large gap is found, use the last index as the end_index
            if end_index is None:
                end_index = indices_above_threshold[-1]
            # Step 3: Calculate arc start time
            arc_start_time = end_index - start_index
            if arc_start_time > 5000 and len(indices_above_threshold) < 50:
                arc_start_time = 0
            # Step 4: Store the result in the condition dictionary
            if arc_start_time > 4000:
                self.condition_dict['ASQ'] = 2
            elif (500 < arc_start_time) and (arc_start_time < 4000):
                self.condition_dict['ASQ'] = 1
            else:
                self.condition_dict['ASQ'] = 0
            self.ignition_voltage_state = "Done"

    

def arc_start_failure(self):
    if self.condition_dict['ASM'] == 1:
        if sum(self.ArcAttemptTrack) == 120 and not self.condition_dict['AON']:    # HF (120 = 3 seconds)
            self.condition_dict['ASF'] = 1
            self.condition_dict['ASA'] = 0
            self.condition_dict['ASM'] = 0
            self.condition_dict['AON'] = 0
            self.condition_dict['ASQ'] = 0 
            return True  
    elif self.condition_dict['ASM'] == 2:
        if sum(self.ArcAttemptTrack) == 400 and not self.condition_dict['AON']:
            self.condition_dict['ASF'] = 1
            self.condition_dict['ASA'] = 0
            self.condition_dict['ASM'] = 0
            self.condition_dict['AON'] = 0
            self.condition_dict['ASQ'] = 0 
            return True             
    return False   