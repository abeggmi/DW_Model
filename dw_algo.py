from collections import deque
import numpy as np
import bisect

class DW_Algorithm:
    def __init__(self, buffer_size=1000):
        self.buffer_size = buffer_size
        self.voltage_buffer = deque(maxlen=buffer_size)
        self.current_buffer = deque(maxlen=buffer_size)
        self.condition_dict = {'ASA': 0, 'AON': 0, 'ASL': 0, 'ASM': 0, 'AST': 0, 'ASF': 0, 'IMO': 0, 'POL': 0, 'AUA':0, 'TUR':0, 'GCI':0, 'GFR':0, 'ASQ':0}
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
        
        #Arc On
        self.ArcOnCriteria = []        
        #Arc Start Failure
        self.ArcStartMon = []              
        #Arc Start 
        self.ASA_Criteria = []  
        self.ASATime = 0
        #Arc Start Time          
        self.HFStartDetect = 0        
        #Arc Stable      
        self.Slope_Criteria = []
        #ACDC
        self.CurrentSign = []           
        #Turbulence
        self.MeanArray = []
        self.RangeArray = []
        self.turbulence_times = []
        #Gas Flow Rate
        self.GasFlowCriteria = []
        #Arc Start Quality
        self.peak_detected = False
        self.voltage_below_35_time = None
        self.rate_of_change_calculated = False
        self.voltage_data_accumulated = np.array([], dtype=float)
        self.samples_needed_for_roc = 2000

    def run(self, voltage_data, current_data):
        for v, i in zip(voltage_data, current_data):
            self.voltage_buffer.append(v)
            self.current_buffer.append(i)
        self.check_conditions()        
        self.time_ticker()
        return self.condition_dict
    
    def time_ticker(self):
        self.chunks_processed += 1

    def check_conditions(self):
        voltage_buffer = np.array(self.voltage_buffer)
        current_buffer = np.array(self.current_buffer)
        self.call_conditions(voltage_buffer, current_buffer, self.condition_dict)

    def call_conditions(self, voltage_buffer, current_buffer, condition_dict):
        """Check conditions."""
        self.update_metrics(voltage_buffer, current_buffer)
        self.arc_start_attempt(voltage_buffer, condition_dict)
        self.arc_on(voltage_buffer, condition_dict)
        self.arc_stable(voltage_buffer, condition_dict)
        self.arc_off(voltage_buffer, condition_dict)
        self.arc_start_failure(voltage_buffer, condition_dict)
        self.acdc(current_buffer, condition_dict)
        self.polarity(voltage_buffer, condition_dict)
        self.arc_voltage(voltage_buffer, current_buffer, condition_dict)
        self.gas_coverage()
        self.gas_flow_rate()
        self.arc_start_quality(voltage_buffer, condition_dict)      
        self.turbulence(voltage_buffer, current_buffer, condition_dict)

    def update_metrics(self, voltage_data, current_data):       
        voltage_chunk = voltage_data[-1000:]#[::10]
        current_chunk = current_data[-1000:]#[::10]
        
        # Calculate metrics for voltage
        self.meanVoltage.append(np.mean(voltage_chunk))
        self.meanVoltageAbs.append(np.mean(np.abs(voltage_chunk)))
        
        # Calculate metrics for current
        self.meanCurrent.append(np.mean(current_chunk))
        self.meanCurrentAbs.append(np.mean(np.abs(current_chunk)))
        
        self.VoltageDownsaple = voltage_data[-1000:][::10]
        self.CurrentDownsaple = current_data[-1000:][::10]
        
        self.VoltageStd.append(np.std(voltage_data[-1000:][::10]))
        
        if self.condition_dict['ASA'] == 1:              # Append the current index to ArcAttemptTrack when ASA is set to 1
            self.ArcAttemptTrack.append(1)

    def arc_start_attempt(self, voltage_buffer, condition_dict):
        condHF = ((self.VoltageDownsaple >= 85)) | ((self.VoltageDownsaple <= -85))
        condTS = ((self.VoltageDownsaple >= 35) & (self.VoltageDownsaple <= 80)) | ((self.VoltageDownsaple <= -35) & (self.VoltageDownsaple >= -80))
        # Find sequences of 10 True in a row
        sequence_length = 3
        conv_HS = np.convolve(condHF, np.ones(sequence_length, dtype=int), 'valid')
        conv_TS = np.convolve(condTS, np.ones(sequence_length, dtype=int), 'valid')        
        # Check is there is a desired sequence
        isHF = np.any(conv_HS == sequence_length)
        isTS = np.any(conv_TS == sequence_length)

        if isHF:
            self.ASA_Criteria.append(2)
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
        self.ArcOnCriteria.append(3 < self.meanVoltageAbs[-1] < 35)   
        if np.all(self.ArcOnCriteria[-10:]) and self.condition_dict['ASA'] == 1 and self.condition_dict['AON'] == 0 and sum(self.ArcAttemptTrack) >= 10:
            self.condition_dict['AON'] = 1
            self.condition_dict['ASF'] = 0
      
    def arc_off(self, voltage_data, condition_dict):
        """Arc Off"""
        if np.mean(self.meanVoltageAbs[-10:]) < 0.5 and condition_dict['AON'] == 1:
            self.peak_detected = False
            self.voltage_below_35_time = None
            self.rate_of_change_calculated = False
            self.voltage_data_accumulated = np.array([], dtype=float)
            keys_to_reset = ['AON', 'ASM', 'ASA', 'ASL', 'ASF', 'AST', 'TUR', 'AUA', 'GFR', 'GCI', 'ASQ']
            for key in keys_to_reset:
                condition_dict[key] = 0


    def arc_start_quality(self, voltage_data, condition_dict):           
        if not self.peak_detected:
            if np.any(voltage_data > 85):
                self.peak_detected = True
  
        if self.peak_detected and self.voltage_below_35_time is None:
            below_35_indices = np.where(voltage_data < 35)[0]
            if below_35_indices.size > 0:
                first_below_35_index = below_35_indices[0]
                absolute_index = (self.chunks_processed - 1) * len(voltage_data) + first_below_35_index
                self.voltage_below_35_time = absolute_index

        if self.voltage_below_35_time and not self.rate_of_change_calculated:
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
    
        if self.meanVoltage[-1] > 3 and mean_slope < 80 and self.condition_dict['ASA'] == 1 and self.condition_dict['AON'] == 1 and self.condition_dict['ASL'] == 0:
            condition_dict['ASL'] = 1     


    def arc_voltage(self, voltage_data, current_data, condition_dict):
        if all(voltage < 3 for voltage in self.meanVoltage[-2:]) and self.meanCurrentAbs[-1] > 15 and self.condition_dict['AON'] == 1 and self.condition_dict['AUA'] == 0 and condition_dict['IMO'] == 1:
            condition_dict['AUA'] = 1    #Arc Voltage to low
        elif all(voltage > 15 for voltage in self.meanVoltage[-2:]) and self.meanCurrentAbs[-1] > 15 and self.condition_dict['AON'] == 1 and self.condition_dict['AUA'] == 0 and condition_dict['IMO'] == 1:
            condition_dict['AUA'] = 2    #Arc Voltage to high
        elif all(3 < voltage < 15 for voltage in self.meanVoltage[-20:]) and condition_dict['IMO'] == 1:   # Voltage has to be betweeo 3 and 15 for 0.5 s. 
            condition_dict['AUA'] = 0

    def arc_start_failure(self, voltage_data, condition_dict):
        self.ArcStartMon.append(self.meanVoltageAbs[-1] < 0.5)  # Add True/False to ArcStartMon   
        
        if sum(self.ArcAttemptTrack) <= 120 and np.all(self.ArcStartMon[-60:]) and self.condition_dict['ASM'] == 1 and self.condition_dict['ASF'] == 0:    # HF (120 = 3 seconds)
            self.condition_dict['ASF'] = 1
            self.condition_dict['ASA'] = 0
            self.condition_dict['ASM'] = 0
            self.condition_dict['AON'] = 0
            self.condition_dict['ASQ'] = 0 
            self.peak_detected = False
            self.voltage_below_35_time = None
            self.rate_of_change_calculated = False
            self.voltage_data_accumulated = np.array([], dtype=float)
            return True  
        elif sum(self.ArcAttemptTrack) <= 400 and np.all(self.ArcStartMon[-60:]) and self.condition_dict['ASM'] == 2 and self.condition_dict['ASF'] == 0:  # Touch Start  (400 = 10 seconds)
            self.condition_dict['ASF'] = 1
            self.condition_dict['ASA'] = 0
            self.condition_dict['ASM'] = 0
            self.condition_dict['AON'] = 0
            self.condition_dict['ASQ'] = 0 
            self.peak_detected = False
            self.voltage_below_35_time = None
            self.rate_of_change_calculated = False
            self.voltage_data_accumulated = np.array([], dtype=float)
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
        if self.condition_dict['AON'] == 1 and self.meanVoltageAbs[-1] > 3 and self.meanCurrentAbs[-1] > 15:# and self.condition_dict['AUA'] == 0:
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
                
            if mean_deviation_percentage > 0.025 and range_deviation_percentage > 3:
                self.condition_dict['TUR'] = 1
                if not self.turbulence_times or self.chunks_processed - self.turbulence_times[-1] >= 20:
                    self.turbulence_times.append(self.chunks_processed)
            elif mean_deviation_percentage < 0.025 and range_deviation_percentage < 3:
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
        if self.condition_dict['AON'] == 1 and self.meanCurrentAbs[-1] > 15 and self.condition_dict['TUR'] == 0 and (self.chunks_processed - self.ASATime) > 60 and len(self.MeanArray) > 2: 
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
            
            if len(self.GasFlowCriteria) >= 10:
                last_ten = self.GasFlowCriteria[-10:]
                if all(x == last_ten[0] for x in last_ten):
                        self.condition_dict['GFR'] = last_ten[0]
                        
    def reset(self):
        self.voltage_buffer = []
        self.current_buffer = []
        self.voltage_buffer = deque(maxlen=self.buffer_size)
        self.current_buffer = deque(maxlen=self.buffer_size)
        
        self.meanVoltage = []
        self.meanVoltageAbs = []
        self.meanCurrent = []
        self.meanCurrentAbs = []
        self.VoltageDownsaple = None
        self.CurrentDownsaple = None
        self.chunks_processed = 0
        self.ArcAttemptTrack = []
        self.VoltageStd = []
        
        #Arc On
        self.ArcOnCriteria = []        
        #Arc Start Failure
        self.ArcStartMon = []              
        #Arc Start 
        self.ASA_Criteria = []  
        self.ASATime = 0
        #Arc Start Time          
        self.HFStartDetect = 0        
        #Arc Stable      
        self.Slope_Criteria = []
        #ACDC
        self.CurrentSign = []           
        #Turbulence
        self.MeanArray = []
        self.RangeArray = []
        self.turbulence_times = []
        #Gas Flow Rate
        self.GasFlowCriteria = []
        #Arc Start Quality
        self.peak_detected = False
        self.voltage_below_35_time = None
        self.rate_of_change_calculated = False
        self.voltage_data_accumulated = np.array([], dtype=float)
        self.samples_needed_for_roc = 2000