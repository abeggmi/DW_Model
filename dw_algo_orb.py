from collections import deque
import numpy as np
import bisect


class DW_Algorithm_orb:
    def __init__(self, buffer_size=1000):
        self.buffer_size = buffer_size
        self.voltage_buffer = deque(maxlen=buffer_size)
        self.current_buffer = deque(maxlen=buffer_size)        
        self.orb_voltage_buffer = deque(maxlen=buffer_size)
        self.orb_switch_buffer = deque(maxlen=10)  # Adjusted for different sampling rate
        self.orb_tacho_buffer = deque(maxlen=10)  # Adjusted for different sampling rate
        self.current_stage = "Preflow"

        #Global Metrics
        self.meanVoltage = []
        self.meanVoltageAbs = []
        self.meanCurrent = []
        self.meanCurrentAbs = []
        self.VoltageDownsaple = None
        self.CurrentDownsaple = None
        self.chunks_processed = 0
        self.ArcAttemptTrack = []
        self.VoltageStd = []
        self.maxVoltageValue = []
        self.minVoltageValue = []
        self.slopes = []
        self.slope_times = []
        self.regression_window = 50
        self.meanTachoAbs = []
                
        # Sequencing
        self.ArcStartTime = 0
        self.UpslopeTime = 0
        self.StartDownslope = 0
        self.DownslopeTime = 0

        #Arc On
        self.ArcOnCriteria = []        
        #Arc Start Failure
        self.ArcStartMon = []              
        #Arc Start 
        self.ASA_Criteria = []  
        self.ASATime = 0
        #Arc Start Time        
        self.StartTime = 0        
        self.HFStartDetect = 0        
        #Arc Stable      
        self.Slope_Criteria = []
        #ACDC
        self.CurrentSign = []           
        #Turbulence
        self.MeanArray = []
        self.RangeArray = []
        self.all_rolling_means = []
        self.turbulence_times = []
        #Gas Flow Rate
        self.GasFlowCriteria = []
        
        #Arc Quality
        self.peak_detected = False
        self.voltage_below_35_time = None
        self.rate_of_change_calculated = False
        self.voltage_data_accumulated = np.array([], dtype=float)
        self.samples_needed_for_roc = 2000        
        self.state = "listening_ignition"
        self.ind_asq = 0
        
        # Pulsing
        self.chunks_processed = 0
        self.mean_current = None
        self.PulsingZeroCrossing = []
        self.CurrentMeanArray = []        
        self.PulsCurrentBuffer = []        
        self.PulsOvershootMax = []
        self.PulsOvershootMin = []
        self.PulsUndershootMax = []
        self.PulsUndershootMin = []       
        self.PulsCrossingUpwards = []
        self.PulsCrossingDownwards = []
        self.hasProcessedVoltages = False
        self.PulsCrossingUpwardsVoltage = []
        self.PulsCrossingDownwardsVoltage = []
        
        
        # Orbital Autocalibration
        self.tacho_integral = []
        self.tacho_switch = []
        self.switch_off_index = []  # Initialize the last switch off index
        self.switch_flag = 1 # 1: Switch on, 0: switch off
        self.orbital_selfcalib = []
        self.estimationFlag = 0
        self.estimationChunk = []
        self.estimateLoc = 0
        
        # Orbital Localisation
        self.orbLoc = []
        
        self.condition_dict = {'ASA': 0, 'AON': 0, 'ASL': 0, 'ASM': 0, 'AST': 0, 'ASF': 0, 'IMO': 0, 'POL': 0, 'AUA':0, 'TUR':0, 'GCI':0, 'GFR':0, 'ASQ':0, 'PT1':0, 'PT2':0, 'PI1':0, 'PI2':0, 'PV1':0, 'PV2':0, 'SEQ':0}
        self.threshold = {'HFUL': 85, 'TSUL':35, 'TSUH':80, 'USLP':0.001, 'TAVE': 0.025, 'TRAN': 5}
        self.stats_dict = {'OCAL': 0}

        print("init finisehd")


    def run(self, voltage_data=None, current_data=None, orb_voltage_data=None, orb_switch_data=None, orb_tacho_data=None):

      
        for v, i in zip(voltage_data, current_data):
            self.voltage_buffer.append(v)
            self.current_buffer.append(i)
            
        if orb_voltage_data is not None:
            for ov in orb_voltage_data:
                self.orb_voltage_buffer.append(ov)

        if orb_switch_data is not None and orb_tacho_data is not None:
            for os, ot in zip(orb_switch_data, orb_tacho_data):
                self.orb_switch_buffer.append(os)
                self.orb_tacho_buffer.append(ot)
            self.tacho_selfcalibration(self.orb_tacho_buffer, self.orb_switch_buffer)
            self.orb_localisation(self.orb_tacho_buffer, self.orb_switch_buffer)
        
        self.time_ticker()
        self.check_conditions()
        return self.condition_dict
    
    def getLoc(self):
        if (len(self.orbLoc) > 0):
            return self.orbLoc[-1]
        else:
            return 0

    
    def setOcal(self, ocal):
        self.stats_dict['OCAL'] = ocal
        print("set ocal value:",ocal)
    
    def get_stats_dict(self):
        return self.stats_dict
    
    def set_stats_dict(self,stats_dict):
        self.stats_dict=stats_dict

    
    def time_ticker(self):
        self.chunks_processed += 1


    def check_conditions(self):
        voltage_buffer = np.array(self.voltage_buffer)
        current_buffer = np.array(self.current_buffer)
        orb_voltage_buffer = np.array(self.orb_voltage_buffer)
        orb_tacho_buffer = np.array(self.orb_tacho_buffer)
        orb_switch_buffer = np.array(self.orb_switch_buffer)
        #self.call_conditions(voltage_buffer, current_buffer, orb_tacho_buffer, orb_switch_buffer, orb_voltage_buffer, self.condition_dict)
        self.update_metrics(voltage_buffer, current_buffer,orb_tacho_buffer, orb_switch_buffer, orb_voltage_buffer)
        self.sequences(voltage_buffer, current_buffer, orb_tacho_buffer, orb_switch_buffer, orb_voltage_buffer, self.condition_dict)

    def call_conditions(self, voltage_buffer, current_buffer, orb_tacho_buffer, orb_switch_buffer, orb_voltage_buffer, condition_dict):
        """Check conditions."""
        # self.time_ticker()
        self.update_metrics(voltage_buffer, current_buffer,orb_tacho_buffer, orb_switch_buffer, orb_voltage_buffer)  
        self.arc_start_attempt(voltage_buffer, condition_dict)
        self.arc_on(voltage_buffer, condition_dict)
        self.arc_stable(voltage_buffer, condition_dict)
        self.arc_start_failure()
        self.acdc(current_buffer, condition_dict)
        self.polarity(voltage_buffer, condition_dict)
        self.arc_voltage(voltage_buffer, current_buffer, condition_dict)
        self.gas_coverage()
        self.gas_flow_rate()
        self.arc_start_quality(voltage_buffer, condition_dict)
        self.turbulence(voltage_buffer, current_buffer, condition_dict)
        self.arc_off(voltage_buffer, condition_dict)
        self.pulsing(voltage_buffer, current_buffer, condition_dict)
        self.tacho_selfcalibration(orb_tacho_buffer, orb_switch_buffer)
        self.orb_localisation(orb_tacho_buffer, orb_switch_buffer)       

    def sequences(self, voltage_buffer, current_buffer, orb_tacho_buffer, orb_switch_buffer, orb_voltage_buffer, condition_dict):
        stages = ["Preflow", "Arc Start", "Upslope", "Rotor delay", "Sectors", "Downslope", "Post Flow"]
        # current_stage = stages[0]
        # Initialize a dictionary to hold the active conditions for each stage
        stage_conditions = {
            "Preflow": ["arc_start_attempt", "arc_start_quality"],
            "Arc Start": ["arc_on", "arc_start_quality", "tacho_selfcalibration", "orb_localisation"],
            "Rotor delay": ["arc_stable", "arc_start_quality", "tacho_selfcalibration", "orb_localisation","acdc", "polarity", "arc_start_failure"],
            "Sectors": ["acdc","arc_stable", "arc_voltage", "turbulence", "polarity", "acdc", "pulsing", "arc_start_failure", "gas_coverage", "gas_flow_ratc", "tacho_selfcalibration", "orb_localisation"],
            "Downslope": ["arc_off", "tacho_selfcalibration", "orb_localisation"],
            "Post Flow": ["arc_off", "tacho_selfcalibration", "orb_localisation"]
        }
        
        def enable_conditions(conditions):
            """Enable only the specified conditions."""
            # # Always call the functions that should be enabled in all stages
            # Call the conditions that are enabled for the current stage
            for condition in conditions:
                if condition == "arc_start_attempt":
                    self.arc_start_attempt(voltage_buffer, condition_dict)
                elif condition == "arc_start_quality":
                    self.arc_start_quality(voltage_buffer, condition_dict)
                elif condition == "arc_on":
                    self.arc_on(voltage_buffer, condition_dict)
                elif condition == "arc_stable":
                    self.arc_stable(voltage_buffer, condition_dict)
                elif condition == "arc_off":
                    self.arc_off(voltage_buffer, condition_dict)
                elif condition == "arc_voltage":
                    self.arc_voltage(voltage_buffer, current_buffer, condition_dict)
                elif condition == "turbulence":
                    self.turbulence(voltage_buffer, current_buffer, condition_dict)
                elif condition == "polarity":
                    self.polarity(voltage_buffer, condition_dict)
                elif condition == "acdc":
                    self.acdc(current_buffer, condition_dict)
                elif condition == "pulsing":
                    self.pulsing(voltage_buffer, current_buffer, condition_dict)
                elif condition == "tacho_selfcalibration":
                    self.tacho_selfcalibration(orb_tacho_buffer, orb_switch_buffer)
                elif condition == "orb_localisation":
                    self.orb_localisation(orb_tacho_buffer, orb_switch_buffer)
                elif condition == "gas_flow_rate":
                    self.gas_flow_rate()
        

        # # Initialize flags for parallel stages
        arc_start_complete = False
        upslope_complete = False
        rotor_delay_complete = False
        
        # Preflow
        if self.current_stage == "Preflow" and self.condition_dict.get("ASA") == 0:
            enable_conditions(stage_conditions[self.current_stage])
        
        # Preflow / Arc Start
        elif self.current_stage == "Preflow" and self.condition_dict.get("ASA") == 1:
            self.current_stage = "Arc Start"
            condition_dict['SEQ'] = self.current_stage
            enable_conditions(stage_conditions[self.current_stage])
       
        # Arc Start / Rotor Delay
        elif self.current_stage == "Arc Start" and self.voltage_below_35_time is not None:
            self.current_stage = "Rotor delay"
            condition_dict['SEQ'] = self.current_stage
            self.ArcStartTime = (self.voltage_below_35_time - self.ind_asq)*0.000025
            print('Arc Start Time: ', self.ArcStartTime)
            enable_conditions(stage_conditions[self.current_stage])
            
        # Rotor Delay / Sectors
        elif self.current_stage == "Rotor delay" and self.meanTachoAbs[-1] > 0.01:
            RotorDelayTime = (self.chunks_processed*1000 - self.voltage_below_35_time)*0.000025
            print('Rotor Delay: ', RotorDelayTime )# 
            self.current_stage = "Sectors"
            condition_dict['SEQ'] = self.current_stage
            enable_conditions(stage_conditions[self.current_stage])
            
        # Sectors / Downslope
        elif self.current_stage == "Sectors" and self.slopes and self.slopes[-1] < -0.02:
            self.current_stage = "Downslope"            
            self.StartDownslope = self.chunks_processed 
            condition_dict['SEQ'] = self.current_stage


        # Downslope / Post Flow
        elif self.current_stage == "Downslope" and self.meanCurrentAbs[-1] < 0.1:            
            self.DownslopeTime = (self.chunks_processed - self.StartDownslope)*0.025
            print('Downslope Time: ', self.DownslopeTime)           
            self.current_stage = "Post Flow"
            condition_dict['SEQ'] = self.current_stage
       
        # Upslope parallel sequence
        elif self.slopes and self.slopes[-1] < 0.01 and self.UpslopeTime == 0:
            self.UpslopeTime = (self.chunks_processed*1000 - self.voltage_below_35_time)*0.000025
            print('Upslope Time: ', self.UpslopeTime)
            enable_conditions(stage_conditions[self.current_stage])
       


    def update_metrics(self, voltage_data, current_data,orb_tacho_data, orb_switch_data, orb_voltage_data):       
        voltage_chunk = voltage_data[-1000:]#[::10]
        current_chunk = current_data[-1000:]#[::10]
        
        # Calculate metrics for voltage
        self.meanVoltage.append(np.mean(voltage_chunk))
        self.meanVoltageAbs.append(np.mean(np.abs(voltage_chunk)))
        
        # Calculate metrics for current
        self.meanCurrent.append(np.mean(current_chunk))
        self.meanCurrentAbs.append(np.mean(np.abs(current_chunk)))
        
        # Calculate metrics for tacho
        self.meanTachoAbs.append(np.mean(np.abs(orb_tacho_data)))

        self.VoltageDownsaple = voltage_data[-1000:][::10]
        self.CurrentDownsaple = current_data[-1000:][::10]
        
        self.VoltageStd.append(np.std(voltage_data[-1000:][::10]))
        
        self.maxVoltageValue.append(np.max(voltage_chunk))
        self.minVoltageValue.append(np.min(voltage_chunk))
        
        if self.condition_dict['ASA'] == 1:              # Append the current index to ArcAttemptTrack when ASA is set to 1
            self.ArcAttemptTrack.append(1)  
            
        integral = np.trapz(orb_tacho_data[np.abs(orb_tacho_data) > 0.1])
        self.tacho_integral.append(integral)
        
        # Perform linear regression if enough new values have been added
        if self.state == "collecting_data" or "calculation_done" and self.voltage_below_35_time is not None:
            # if len(self.meanCurrent) >= self.regression_window and self.chunks_processed > (self.voltage_below_35_time // 1000):
            if len(self.meanCurrent) >= self.regression_window and self.chunks_processed > (self.voltage_below_35_time // 1000)+self.regression_window:
                self.calculate_slope()
                # self.all_rolling_means.append(self.meanCurrent[-1])
    
    def calculate_slope(self):
        # Use the most recent regression_window values for linear regression
        y = np.array(self.meanCurrent[-self.regression_window:])
        x = np.arange(len(self.meanCurrent) - self.regression_window, len(self.meanCurrent))
        
        # Normalize x to prevent overflow
        x = x - np.mean(x)
        
        # Calculate slope using the formula
        n = len(x)
        sum_x = np.sum(x)
        sum_y = np.sum(y)
        sum_xx = np.sum(x * x)
        sum_xy = np.sum(x * y)
        
        slope = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x**2)
        self.slopes.append(slope)
        self.all_rolling_means.append(slope)

    def arc_start_attempt(self, voltage_buffer, condition_dict):
        if condition_dict['ASA'] == 0 and condition_dict['AON'] == 0:
            condHF = ((voltage_buffer >= 85)) | ((voltage_buffer <= -85))
            condTS = ((voltage_buffer >= 35) & (voltage_buffer <= 80)) | ((voltage_buffer <= -35) & (voltage_buffer >= -80))              
            sequence_length = 3
            conv_HS = np.convolve(condHF, np.ones(sequence_length, dtype=int), 'valid')
            conv_TS = np.convolve(condTS, np.ones(sequence_length, dtype=int), 'valid')        
            # Check is there is a desired sequence
            isHF = np.any(conv_HS == sequence_length)
            isTS = np.any(conv_TS == sequence_length)
            if isHF:
                self.ASA_Criteria.append(2)
                if self.ASATime == 0:
                    self.ASATime = self.chunks_processed
            elif isTS:
                self.ASA_Criteria.append(1)
                if self.ASATime == 0:
                    self.ASATime = self.chunks_processed
            else:
                self.ASA_Criteria.append(0)
            # Set flags for condition_dict 
            if 2 in self.ASA_Criteria[-3:] and condition_dict['AON'] == 0 and condition_dict['ASA'] == 0:
                condition_dict['ASA'] = 1
                condition_dict['ASM'] = 1
            elif 1 in self.ASA_Criteria[-3:] and (self.chunks_processed - self.ASATime >= 2) and condition_dict['AON'] == 0 and condition_dict['ASA'] == 0:
                condition_dict['ASA'] = 1
                condition_dict['ASM'] = 2                
    

    def arc_on(self, voltage_data, condition_dict):
        self.ArcOnCriteria.append(3 < self.meanVoltageAbs[-1] < self.threshold['TSUH'])   
        # print(np.all(self.ArcOnCriteria[-20:]))
        if np.all(self.ArcOnCriteria[-10:]) and self.condition_dict['ASA'] == 1 and self.condition_dict['AON'] == 0 and sum(self.ArcAttemptTrack) >= 10:
            self.condition_dict['AON'] = 1
            self.condition_dict['ASF'] = 0


    def arc_off(self, voltage_data, condition_dict):
        """Arc Off"""
        if np.mean(self.meanVoltageAbs[-10:]) < 0.5 and condition_dict['AON'] == 1:
            self.StartTime = 0
            self.ASATime = 0
            self.peak_detected = False
            self.voltage_below_35_time = None
            self.rate_of_change_calculated = False
            self.voltage_data_accumulated = np.array([], dtype=float)
            self.ASA_Criteria = []  
            self.chunks_processed = 0
            self.mean_current = None
            self.PulsingZeroCrossing = []
            self.CurrentMeanArray = []
            self.PulsCurrentBuffer = []
            self.orbLoc = []
            keys_to_reset = ['AON', 'ASM', 'ASA', 'ASL', 'ASF', 'AST', 'TUR', 'AUA', 'GFR', 'GCI', 'ASQ', 'PT1', 'PT2', 'PI1', 'PI2']
            for key in keys_to_reset:
                condition_dict[key] = 0    
        

    def arc_start_quality(self, voltage_data, condition_dict):
        voltage_data = np.array(voltage_data)
        if self.state == "listening_ignition":
            if np.any(voltage_data > 85):
                self.ind_asq = (self.chunks_processed-1) * len(voltage_data) + np.where(voltage_data > 85)[0][0]
                self.state = "listening_descendingFlank"
                self.arc_start_quality(voltage_data, condition_dict)
                return
        
        if self.state == "listening_descendingFlank":            
            below_35_indices = np.where(voltage_data < 35)[0]
            if below_35_indices.size > 0:
                valid_indices = (self.chunks_processed-1) * len(voltage_data) + below_35_indices
                valid_indices = valid_indices[valid_indices > self.ind_asq]
                if len(valid_indices) > 0:                    
                    first_below_35_index = valid_indices[0]
                    absolute_index = first_below_35_index
                    self.voltage_below_35_time = absolute_index
                    self.state = "collecting_data"
                    self.voltage_data_accumulated = voltage_data[first_below_35_index:]
                    start_index = first_below_35_index - (self.chunks_processed-1) * len(voltage_data)
                    self.voltage_data_accumulated = voltage_data[start_index:]

        elif self.state == "collecting_data":
            if self.voltage_data_accumulated.size < self.samples_needed_for_roc:
                self.voltage_data_accumulated = np.append(self.voltage_data_accumulated, voltage_data)
            
            if self.voltage_data_accumulated.size >= self.samples_needed_for_roc:
                # Calculate RoC for the accumulated data
                roc_values = np.abs(np.diff(self.voltage_data_accumulated[:self.samples_needed_for_roc]))
                mean_roc = roc_values.mean()
                condition_dict['ASQ'] = np.around(mean_roc, decimals=4)
                self.rate_of_change_calculated = True


    def arc_stable(self, voltage_data, condition_dict):
        diff = np.diff(self.VoltageDownsaple)   #Calculate discrete differences along the dataset
        voltage_slope = np.abs(np.mean(diff))   #
        self.Slope_Criteria.append(voltage_slope)       
        mean_slope = np.mean(self.Slope_Criteria[-30:])      
        self.all_rolling_means.append(mean_slope)
    
        if self.meanVoltage[-1] > 3 and mean_slope < self.threshold['TSUH'] and self.condition_dict['ASA'] == 1 and self.condition_dict['AON'] == 1 and self.condition_dict['ASL'] == 0:
            condition_dict['ASL'] = 1 
          


    def arc_voltage(self, voltage_data, current_data, condition_dict):
        if all(voltage < 3 for voltage in self.meanVoltage[-2:]) and self.meanCurrentAbs[-1] > 15 and self.condition_dict['AON'] == 1 and self.condition_dict['AUA'] == 0 and condition_dict['IMO'] == 1:
            condition_dict['AUA'] = 1    #Arc Voltage to low
        elif all(voltage > 15 for voltage in self.meanVoltage[-2:]) and self.meanCurrentAbs[-1] > 15 and self.condition_dict['AON'] == 1 and self.condition_dict['AUA'] == 0 and condition_dict['IMO'] == 1:
            condition_dict['AUA'] = 2    #Arc Voltage to high
        elif all(3 < voltage < 15 for voltage in self.meanVoltage[-20:]) and condition_dict['IMO'] == 1:   # Voltage has to be betweeo 3 and 15 for 0.5 s. 
            condition_dict['AUA'] = 0 
            
            
    
    def arc_start_failure(self):
        self.ArcStartMon.append(self.meanVoltageAbs[-1] < 0.5)  # Add True/False to ArcStartMon   
        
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
            
    def acdc(self, current_data, condition_dict):   
        checkPos = np.any(current_data[-1000:] > 0.1)
        checkNeg = np.any(current_data[-1000:] < -0.1)
        self.CurrentSign.append(int(checkPos and checkNeg))
        if self.condition_dict['AON'] == 1 and len(self.CurrentSign) > 5 and sum(self.CurrentSign[-5:]) >= 1 and self.condition_dict['IMO'] == 0:
            self.condition_dict['IMO'] = 2   #AC
        elif self.condition_dict['AON'] == 1 and len(self.CurrentSign) > 5 and sum(self.CurrentSign[-5:]) < 1 and self.condition_dict['IMO'] == 0:
            self.condition_dict['IMO'] = 1   #DC

    def polarity(self, voltage_data, condition_dict):   #NUR WENN DC, pos/neg relevant nach Arc On
        if self.condition_dict['AON'] == 1 and self.meanVoltage[-1] > 0.1 and self.condition_dict['POL'] == 0:
            self.condition_dict['POL'] = 1            
        elif self.condition_dict['AON'] == 1 and self.meanVoltage[-1] < 0.1 and self.condition_dict['POL'] == 0:
            self.condition_dict['POL'] = 2    

    def turbulence(self, voltage_data, current_data, condition_dict):              
        if self.condition_dict['AON'] == 1 and self.meanVoltageAbs[-1] > 4 and self.meanCurrentAbs[-1] > 15:# and self.condition_dict['AUA'] == 0:
            latest_mean = self.meanVoltage[-1]
            latest_range = np.max(self.VoltageDownsaple) - np.min(self.VoltageDownsaple)

            self.MeanArray.append(latest_mean)  # Directly set the rolling mean to the current mean
            self.RangeArray.append(latest_range)
            
            if len(self.MeanArray) < 100:
                RolMean = sum(self.MeanArray) / len(self.MeanArray)  
                RolRange = sum(self.RangeArray) / len(self.RangeArray)  
            else:
                RolMean = sum(self.MeanArray[-100:]) / 100
                RolRange = sum(self.RangeArray[-100:]) / 100
          
            mean_deviation_percentage = (latest_mean/RolMean)-1
            range_deviation_percentage = (latest_range/RolRange)-1
            
            self.all_rolling_means.append(range_deviation_percentage)
            if mean_deviation_percentage > self.threshold['TAVE'] and range_deviation_percentage > self.threshold['TRAN']:
                self.condition_dict['TUR'] = 1
                if not self.turbulence_times or self.chunks_processed - self.turbulence_times[-1] >= 20:
                    self.turbulence_times.append(self.chunks_processed)
            elif mean_deviation_percentage < self.threshold['TAVE'] and range_deviation_percentage < self.threshold['TRAN']:
                self.condition_dict['TUR'] = 0


    def gas_coverage(self):
        #Using binary search: Checks the first index which is relevant for us if we want to check possible turbulences in the last 400 values. 
        start_index = self.chunks_processed - 400  
        insertion_point = bisect.bisect_left(self.turbulence_times, start_index)
        
        if len(self.turbulence_times[insertion_point:]) >= 3:
            self.condition_dict['GCI'] = 1
            return True
        else:
            self.condition_dict['GCI'] = 0
            return False

    def gas_flow_rate(self):
        if self.condition_dict['AON'] == 1 and sum(self.ArcAttemptTrack) > 200 and self.meanCurrentAbs[-1] > 15 and self.condition_dict['TUR'] == 0 and (self.chunks_processed - self.ASATime) > 60 and len(self.MeanArray) > 2: 
            if len(self.MeanArray) < 50:
                RolMean = sum(self.MeanArray[:-1]) / (len(self.MeanArray) - 1)
            else:
                RolMean = sum(self.MeanArray[-51:-1]) / 50                     
                    
            shift = np.abs(self.meanVoltage[-1] - RolMean)
                        
            if len(self.VoltageStd) >= 50:
                rolling_std = sum(self.VoltageStd[-51:-1]) / 50  
            elif len(self.VoltageStd) < 50:
                rolling_std = sum(self.VoltageStd[:-1]) / (len(self.VoltageStd)-1)
            
            if rolling_std < 0.045 and shift < 0.2 and rolling_std is not None:
                self.GasFlowCriteria.append(1)
            elif 0.045 <= rolling_std <= 0.055 and shift < 0.2 and rolling_std is not None:
                self.GasFlowCriteria.append(2)
            elif 0.055 <= rolling_std and shift < 0.2 and rolling_std is not None:
                self.GasFlowCriteria.append(3)
            
            if len(self.GasFlowCriteria) >= 20:
                last_ten = self.GasFlowCriteria[-20:]
                if all(x == last_ten[0] for x in last_ten):
                        self.condition_dict['GFR'] = last_ten[0]


   
    def pulsing(self, voltage_data, current_data, condition_dict):        
        pulsing = 1 if np.max(self.meanCurrentAbs[-10:]) - np.min(self.meanCurrentAbs[-10:]) > 5 and self.condition_dict['IMO'] == 1 else 0

        if self.condition_dict['AON'] == 1 and (self.chunks_processed - self.ASATime) < 400 and self.condition_dict['PT1'] == 0 and pulsing == 1:
            self.CurrentMeanArray.append(self.meanCurrent[-1])
            
            if len(self.CurrentMeanArray) > 120:
                current_mean_deque = deque(self.CurrentMeanArray, maxlen=120)
                CurrentRolMean = sum(current_mean_deque) / 120
                
                # Efficient zero-crossing detection
                condition_upwards = (current_data[:-1] <= CurrentRolMean) & (current_data[1:] > CurrentRolMean)
                condition_downwards = (current_data[:-1] > CurrentRolMean) & (current_data[1:] <= CurrentRolMean)
                crossing_upwards = (np.where(condition_upwards)[0] + 1)+self.chunks_processed * 1000
                crossing_downwards = (np.where(condition_downwards)[0] + 1)+self.chunks_processed * 1000
                if crossing_upwards.size > 0:
                    self.PulsCrossingUpwards.extend(crossing_upwards)
                # Extend PulsCrossingDownwards only if crossing_downwards is not empty
                if crossing_downwards.size > 0:
                    self.PulsCrossingDownwards.extend(crossing_downwards)
                
                crossings = np.where(condition_upwards | condition_downwards)[0] + 1
                crossings += self.chunks_processed * 1000
                
                if crossings.size > 0:
                    self.PulsingZeroCrossing.extend(crossings)
                
                if len(self.PulsingZeroCrossing) > 5:
                    crossing_intervals = np.diff(self.PulsingZeroCrossing)
                    t1_times = crossing_intervals[1::2]
                    t2_times = crossing_intervals[0::2]
                    self.condition_dict['PT1'] = round((np.mean(t1_times) if t1_times.size > 0 else 0) * 0.000025, 5)
                    self.condition_dict['PT2'] = round((np.mean(t2_times) if t2_times.size > 0 else 0) * 0.000025, 5)
            
            # Condition for updating histograms and current buffer
            if self.condition_dict['PI1'] == 0:
                if len(self.PulsCurrentBuffer) < 100000:
                    self.PulsCurrentBuffer.extend(current_data)
                else:
                    hist, bin_edges = np.histogram(self.PulsCurrentBuffer, bins=1000, density=True)
                    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                    I1_index = np.argmax(hist)
                    I1 = round(bin_centers[I1_index], 2)
                    hist[I1_index] = 0  # zero out the peak to find the second peak
                    I2_index = np.argmax(hist)
                    I2 = round(bin_centers[I2_index], 2)
                    if abs(I2 - I1) > 1:
                        self.condition_dict['PI1'] = I1
                        self.condition_dict['PI2'] = I2
                        
        
        if self.condition_dict['AON'] == 1 and self.condition_dict['PT1'] != 0 and (self.chunks_processed - self.ASATime) > 401:
            if not self.hasProcessedVoltages:
                for i in range(len(self.PulsCrossingUpwards)):
                    index = self.PulsCrossingUpwards[i]
                    chunk_index = int((index // 1000) - 1)
                    OvershootMaxV = np.max([self.maxVoltageValue[chunk_index], self.maxVoltageValue[chunk_index+1]])
                    lower_index = int(self.PulsCrossingDownwards[-2] + (7/8)*(self.PulsCrossingUpwards[-1] - self.PulsCrossingDownwards[-2]))
                    LowerPlateauV = self.minVoltageValue[int(lower_index // 1000)]
                    # print(int(self.PulsCrossingDownwards[-2])*0.000025)
                    self.PulsOvershootMax.append(OvershootMaxV)          
                    self.PulsUndershootMax.append(LowerPlateauV)
                for i in range(len(self.PulsCrossingDownwards)):
                    index = self.PulsCrossingDownwards[i]
                    chunk_index = int((index // 1000) - 1)
                    UndershootMinV = np.min([self.minVoltageValue[chunk_index], self.minVoltageValue[chunk_index+1], self.minVoltageValue[chunk_index+2]])
                    higher_index = int(self.PulsCrossingUpwards[-1] + (7/8)*(self.PulsCrossingDownwards[-1] - self.PulsCrossingUpwards[-1]))
                    HigherPlateauV = self.maxVoltageValue[int(higher_index // 1000)]
                    # print(int(self.PulsCrossingUpwards[-2])*0.000025)
                    self.PulsUndershootMin.append(UndershootMinV) 
                    self.PulsOvershootMin.append(HigherPlateauV) 
                self.condition_dict['PV1'] = round(((np.mean(self.PulsOvershootMax)-np.mean(self.PulsOvershootMin))/np.mean(self.PulsOvershootMin))*100,2)
                self.condition_dict['PV2'] = round(((np.mean(self.PulsUndershootMax)-np.mean(self.PulsUndershootMin))/np.mean(self.PulsUndershootMax))*100,2)
                self.hasProcessedVoltages = True  # Set the flag to True after processing

        

#####################################################
################## ORBITAL WELDING ##################
    def tacho_selfcalibration(self, tacho_data, switch_data, switch_threshold=0.5):         
        
        # Create binary switch value
        switch_values = np.where(np.abs(switch_data) <= switch_threshold, 0, 1)
        self.tacho_switch.extend(switch_values)

   # Track switch off events
        if len(self.tacho_switch) > 1: 
               
            if self.tacho_switch[-1] == 0 and self.switch_flag == 1:   #Switch is off but was on so far
                self.switch_flag = 0
                self.switch_off_index.append(self.chunks_processed - 1)
                # Calculate the sum of integrals between 1. and 2. switch off events
                if len(self.switch_off_index) == 2:
                    print("2x switch off")
                    start_index = self.switch_off_index[-2]
                    end_index = self.switch_off_index[-1]
                    summed_integrals = np.sum(self.tacho_integral[start_index:end_index])
                    self.stats_dict['OCAL'] = 360/summed_integrals
    
            if len(self.tacho_switch) > 1 and self.tacho_switch[-1] == 1 and self.switch_flag == 0:   #Switch in on but was off
                self.switch_flag = 1

        
    def orb_localisation(self, tacho_data, switch_data, switch_threshold=0.5):   
        ## Estimation for localisation if no calibration value avaiable
        if np.abs(np.mean(tacho_data)) > 0.01 and self.switch_flag == 1 and self.estimationFlag == 0:
            self.estimationChunk.append(self.chunks_processed - 1)
        elif np.abs(np.mean(tacho_data)) > 0.01 and self.switch_flag == 0 and self.estimationFlag == 0:
            self.estimationFlag = 1
            self.estimateLoc = 6.0/(np.sum(self.tacho_integral[self.estimationChunk[0]:self.estimationChunk[-1]]))   
 
        if self.stats_dict['OCAL'] == 0:
            self.orbLoc.append(np.abs(np.sum(self.tacho_integral[:self.chunks_processed])*np.array(self.estimateLoc))) 
        else:
            self.orbLoc.append(np.abs(np.sum(self.tacho_integral[:self.chunks_processed])*np.array(self.stats_dict['OCAL'])))
            
    def reset(self):
        self.voltage_buffer = deque(maxlen=self.buffer_size)
        self.current_buffer = deque(maxlen=self.buffer_size)        
        self.orb_voltage_buffer = deque(maxlen=self.buffer_size)
        self.orb_switch_buffer = deque(maxlen=10)  # Adjusted for different sampling rate
        self.orb_tacho_buffer = deque(maxlen=10)  # Adjusted for different sampling rate

        #Global Metrics
        self.meanVoltage = []
        self.meanVoltageAbs = []
        self.meanCurrent = []
        self.meanCurrentAbs = []
        self.VoltageDownsaple = None
        self.CurrentDownsaple = None
        self.chunks_processed = 0
        self.ArcAttemptTrack = []
        self.VoltageStd = []
        self.maxVoltageValue = []
        self.minVoltageValue = []
        
        #Arc On
        self.ArcOnCriteria = []        
        #Arc Start Failure
        self.ArcStartMon = []              
        #Arc Start 
        self.ASA_Criteria = []  
        self.ASATime = 0
        #Arc Start Time        
        self.StartTime = 0        
        self.HFStartDetect = 0        
        #Arc Stable      
        self.Slope_Criteria = []
        #ACDC
        self.CurrentSign = []           
        #Turbulence
        self.MeanArray = []
        self.RangeArray = []
        self.all_rolling_means = []
        self.turbulence_times = []
        #Gas Flow Rate
        self.GasFlowCriteria = []
        
        #Arc Quality
        self.peak_detected = False
        self.voltage_below_35_time = None
        self.rate_of_change_calculated = False
        self.voltage_data_accumulated = np.array([], dtype=float)
        self.samples_needed_for_roc = 2000        
        self.state = "listening_ignition"
        self.ind_asq = 0
        
        # Pulsing
        self.chunks_processed = 0
        self.mean_current = None
        self.PulsingZeroCrossing = []
        self.CurrentMeanArray = []        
        self.PulsCurrentBuffer = []        
        self.PulsOvershootMax = []
        self.PulsOvershootMin = []
        self.PulsUndershootMax = []
        self.PulsUndershootMin = []       
        self.PulsCrossingUpwards = []
        self.PulsCrossingDownwards = []
        self.hasProcessedVoltages = False
        self.PulsCrossingUpwardsVoltage = []
        self.PulsCrossingDownwardsVoltage = []
        
        
        # Orbital Autocalibration
        self.tacho_integral = []
        self.tacho_switch = []
        self.switch_off_index = []  # Initialize the last switch off index
        self.switch_flag = 1 # 1: Switch on, 0: switch off
        self.orbital_selfcalib = []
        self.estimationFlag = 0
        self.estimationChunk = []
        self.estimateLoc = 0
        
        # Orbital Localisation
        self.orbLoc = []
        
        self.condition_dict = {'ASA': 0, 'AON': 0, 'ASL': 0, 'ASM': 0, 'AST': 0, 'ASF': 0, 'IMO': 0, 'POL': 0, 'AUA':0, 'TUR':0, 'GCI':0, 'GFR':0, 'ASQ':0, 'PT1':0, 'PT2':0, 'PI1':0, 'PI2':0, 'PV1':0, 'PV2':0}
        self.threshold = {'HFUL': 85, 'TSUL':35, 'TSUH':80, 'USLP':0.001, 'TAVE': 0.025, 'TRAN': 5}
        self.stats_dict = {'OCAL': 0}

        
        
        