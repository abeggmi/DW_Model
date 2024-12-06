from collections import deque
import numpy as np
import bisect
from sklearn.cluster import KMeans

from DW_Model.data_handler import DataHandler
from DW_Model.position_tracker import PositionTracker
from DW_Model.welding_state import WeldingStateMachine

from DW_Model.conditions import arc_start, arc_stability
#arc_start.arc_start_attempt(...)


class DW_Algorithm:
    def __init__(self, buffer_size=4000):
        self.data_handler = DataHandler(buffer_size)
        self.position_tracker = PositionTracker() 
        self.state_machine = WeldingStateMachine()
       

        self.condition_functions = {
            'arc_start_attempt': arc_start.arc_start_attempt,
            'arc_on': arc_start.arc_on,
            'arc_start_quality': arc_start.arc_start_quality,
            'arc_stable': arc_stability.arc_stable,
            'arc_voltage': arc_stability.arc_voltage
            #'arc_stable': arc_stability.arc_stable,
            # Add other functions as needed
        }




        #State Machine
        self.time_elapsed = 0

        #Global Metrics
        self.meanVoltage = []
        self.meanVoltageAbs = []
        self.meanCurrent = []
        self.meanCurrentAbs = []
        self.VoltageDownsaple = None
        self.CurrentDownsaple = None
        self.chunks_processed = 0
        self.chunks_processed_loc = 0
        self.ArcAttemptTrack = []
        self.VoltageStd = []
        self.maxVoltageValue = []
        self.minVoltageValue = []        
        self.meanToothrack = []
        
        #Arc Start 
        self.ASA_Criteria = []  
        self.ASATime = 0

        #Arc On
        self.ArcOnCriteria = []        
        #Arc Start 
        #self.ASA_Criteria = []  
        #self.ASATime = 0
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
        self.PulsVoltageBuffer = []       
        self.PulsOvershootMax = []
        self.PulsOvershootMin = []
        self.PulsUndershootMax = []
        self.PulsUndershootMin = []       
        self.PulsCrossingUpwards = []
        self.PulsCrossingDownwards = []
        self.hasProcessedVoltages = False
        self.PulsCrossingUpwardsVoltage = []
        self.PulsCrossingDownwardsVoltage = []        
        self.kmeansFlag = 0
        self.thresh = 0

        # Heat Input
        self.heat_input_list = []
        
        
        # Orbital Localisation
        self.orbLoc = []
        
        self.condition_dict = {'ASA': 0, 'AON': 0, 'ASL': 0, 'ASM': 0, 'AST': 0, 'ASF': 0, 'IMO': 0, 'POL': 0, 'AUA':0, 'TUR':0, 'GCI':0, 'GFR':0, 'ASQ':0, 'PT1':0, 'PT2':0, 'PI1':0, 'PI2':0, 'PV1':0, 'PV2':0}
        self.threshold = {'HFUL': 85, 'TSUL':35, 'TSUH':80, 'USLP':0.001, 'TAVE': 0.015, 'TRAN': 5}
        self.stats_dict = {}


    def run(self, voltage_data=None, current_data=None, toothrack_data=None, z_axis_data=None,
            orb_voltage_data=None, orb_switch_data=None, orb_tacho_data=None):
      
        # Update data buffers using DataHandler
        self.data_handler.update_buffers(
            voltage_data=voltage_data,
            current_data=current_data,
            toothrack_data=toothrack_data,
            z_axis_data=z_axis_data,
            orb_voltage_data=orb_voltage_data,
            orb_switch_data=orb_switch_data,
            orb_tacho_data=orb_tacho_data
        )
        
        self.time_ticker()
        self.update_metrics()  

        self.voltage_buffer = np.array(self.data_handler.voltage_buffer)
        self.current_buffer = np.array(self.data_handler.current_buffer)
        self.toothrack_buffer = np.array(self.data_handler.toothrack_buffer)
        self.z_axis_buffer = np.array(self.data_handler.z_axis_buffer)
        self.orb_voltage_buffer = np.array(self.data_handler.orb_voltage_buffer)
        self.orb_tacho_buffer = np.array(self.data_handler.orb_tacho_buffer)
        self.orb_switch_buffer = np.array(self.data_handler.orb_switch_buffer)
        
        self.position_tracker.position(toothrack_data, self.condition_dict)
        self.position_tracker.local_velocity(self.chunks_processed_loc)
        self.position_tracker.weldhead_movement_detection(self.meanToothrack, threshold_trend=0.5)
        self.position_tracker.process_z_axis_data(self.z_axis_buffer, self.voltage_buffer[-1000:], self.condition_dict)

        # Get conditions to check based on current state
        conditions_to_check = self.state_machine.get_conditions_to_check()

        # Get the arguments for condition functions
        condition_args = self.get_condition_args()

        for condition_name in conditions_to_check:
            condition_function = self.get_condition_function(condition_name)
            if condition_function:
                args = condition_args.get(condition_name, {})
                # Pass self to condition functions
                condition_function(self, **args)
            else:
                pass
                #print(f"Condition {condition_name} not implemented.")

        # Update state machine based on updated conditions
        previous_state = self.state_machine.current_state
        self.state_machine.update_state(self.condition_dict, self.time_elapsed)
        if self.state_machine.current_state != previous_state:
            print(f"State changed from {previous_state} to {self.state_machine.current_state}")
            print(f"Current Condition Dict: {self.condition_dict}")

        #self.check_conditions()
        return self.condition_dict
    

    

    def get_condition_function(self, condition_name):
        return self.condition_functions.get(condition_name, None)


    def get_condition_args(self):
        return {
            'arc_start_attempt': {
            'voltage_buffer': self.voltage_buffer[-1000:],
            'chunks_processed': self.chunks_processed
        },
            'arc_on': {},
            'arc_stable': {},
            'arc_voltage': {},
            'arc_start_failure': {},  # No arguments
            'acdc': {'current_data': self.current_buffer[-1000:]},
            'polarity': {},
            'arc_start_quality': {'voltage_data': self.voltage_buffer[-1000:]},
            'turbulencePulse': {},
            'turbulence': {},
            'arc_off': {},
            'pulsingV2': {
                'voltage_data': self.voltage_buffer,
                'current_data': self.current_buffer
            },
            'heat_input': {}, 
            'gas_coverage': {}, 
        }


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
        self.chunks_processed_loc += 1

 


    def update_metrics(self):
        # Access data from data_handler
        voltage_data = np.array(self.data_handler.voltage_buffer)
        current_data = np.array(self.data_handler.current_buffer)
        toothrack_buffer = np.array(self.data_handler.toothrack_buffer)
        # Access other data buffers if needed, e.g., orb_tacho_data, orb_switch_data, orb_voltage_data

        # Get the latest 1000 samples
        voltage_chunk = voltage_data[-1000:]
        current_chunk = current_data[-1000:]

        # Calculate metrics for voltage
        if voltage_chunk.size > 0:
            self.meanVoltage.append(np.mean(voltage_chunk))
            self.meanVoltageAbs.append(np.mean(np.abs(voltage_chunk)))
            self.VoltageDownsaple = voltage_chunk[::10]
            self.VoltageStd.append(np.std(voltage_chunk[::10]))
            self.maxVoltageValue.append(np.max(voltage_chunk))
            self.minVoltageValue.append(np.min(voltage_chunk))
        else:
            # Handle case when no data is available
            self.meanVoltage.append(0)
            self.meanVoltageAbs.append(0)
            self.VoltageDownsaple = np.array([])
            self.VoltageStd.append(0)
            self.maxVoltageValue.append(0)
            self.minVoltageValue.append(0)

        # Calculate metrics for current
        if current_chunk.size > 0:
            self.meanCurrent.append(np.mean(current_chunk))
            self.meanCurrentAbs.append(np.mean(np.abs(current_chunk)))
            self.CurrentDownsaple = current_chunk[::10]
        else:
            # Handle case when no data is available
            self.meanCurrent.append(0)
            self.meanCurrentAbs.append(0)
            self.CurrentDownsaple = np.array([])

        # Calculate metrics for toothrack
        if toothrack_buffer.size > 0:
            self.meanToothrack.append(np.mean(toothrack_buffer))
        else:
            self.meanToothrack.append(0)

        # Update ArcAttemptTrack based on ASA condition
        if self.condition_dict.get('ASA', 0) == 1:
            self.ArcAttemptTrack.append(1)


  

    def heat_input(self):
        valid_velocity = next((v for v in reversed(self.position_tracker.velocity_list) if not np.isnan(v)), np.nan)

        if np.isnan(valid_velocity):        
            return 0 

        if valid_velocity > 1e-6:  # Avoid division by zero
            heat_input = (self.meanVoltage[-1] * self.meanCurrent[-1]) / valid_velocity
            self.heat_input_list.append(heat_input)
        else:
            self.heat_input_list.append(0) # If velocity is invalid , set heat input to 0
        #print(self.heat_input_list[-1], self.meanVoltage[-1], self.meanCurrent[-1], valid_velocity)


         
    

    #def arc_on(self):
    #    self.ArcOnCriteria.append(3 < self.meanVoltageAbs[-1] < 35)   
    #    # print(np.all(self.ArcOnCriteria[-20:]))
    #    if np.all(self.ArcOnCriteria[-10:]) and self.condition_dict['ASA'] == 1 and self.condition_dict['AON'] == 0 and sum(self.ArcAttemptTrack) >= 10:
    #        self.condition_dict['AON'] = 1
    #        self.condition_dict['ASF'] = 0


    def arc_off(self):
        """Arc Off"""
        if np.mean(self.meanVoltageAbs[-10:]) < 0.5 and self.condition_dict['AON'] == 1:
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
            self.mean_dist_value = 0
            self.PulsCurrentBuffer = []
            self.Z_axis_State = None
            self.init_pos_buffer = []
            self.positionFlag = 0
            self.period_time_detrended = 0
            self.positionFlagCollect = 0
            self.kmeansFlag = 0

            self.ZCalib = np.array([])
            keys_to_reset = ['AON', 'ASM', 'ASA', 'ASL', 'ASF', 'AST', 'TUR', 'AUA', 'GFR', 'GCI', 'ASQ', 'PT1', 'PT2', 'PI1', 'PI2']
            for key in keys_to_reset:
                self.condition_dict[key] = 0    
        



            
            
    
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
    


    def turbulence(self):              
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
            
            if mean_deviation_percentage > self.threshold['TAVE'] and 0 < range_deviation_percentage < 1.5:
                self.condition_dict['TUR'] = 1
                if not self.turbulence_times or self.chunks_processed - self.turbulence_times[-1] >= 20:
                    self.turbulence_times.append(self.chunks_processed)
            elif mean_deviation_percentage < self.threshold['TAVE'] and range_deviation_percentage < self.threshold['TRAN']:
                self.condition_dict['TUR'] = 0
            #print(self.meanVoltage[-1], self.condition_dict['TUR'], mean_deviation_percentage, range_deviation_percentage)
            

    def turbulencePulse(self):       
        # rolling mean, rolling max, rolling min berechnen
        # threshold setzen       self.ASATime = self.chunks_processed   
        if self.condition_dict['AON'] == 1 and self.meanVoltageAbs[-1] > 4 and self.meanCurrentAbs[-1] > 30 and self.chunks_processed - self.ASATime > 250:# and self.condition_dict['AUA'] == 0:
            
            latest_mean = np.mean(self.meanVoltage[-10:])
            latest_range = np.max(self.meanVoltage[-10:])

            self.MeanArray.append(latest_mean)  # Directly set the rolling mean to the current mean
            self.RangeArray.append(latest_range)
            
            if len(self.MeanArray) < 10:
                RolMean = sum(self.MeanArray) / len(self.MeanArray)  
                RolRange = sum(self.RangeArray) / len(self.RangeArray)  
            else:
                RolMean = sum(self.MeanArray[-10:]) / 10
                RolRange = sum(self.RangeArray[-10:]) / 10
          
            mean_deviation_percentage = (latest_mean/RolMean)-1
            range_deviation_percentage = (latest_range/RolRange)-1            
            
            if mean_deviation_percentage > self.threshold['TAVE'] and 0 < range_deviation_percentage < 0.05:
                self.condition_dict['TUR'] = 1
                if not self.turbulence_times or self.chunks_processed - self.turbulence_times[-1] >= 20:
                    self.turbulence_times.append(self.chunks_processed)
            elif mean_deviation_percentage < self.threshold['TAVE'] and range_deviation_percentage < self.threshold['TRAN']:
                self.condition_dict['TUR'] = 0
            #print(self.meanVoltage[-1], self.condition_dict['TUR'], mean_deviation_percentage, range_deviation_percentage)

    def gas_coverage(self):
        #Using binary search: Checks the first index which is relevant for us if we want to check possible turbulences in the last 400 values. 
        if self.chunks_processed > 400:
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

        if self.condition_dict['AON'] == 1 and (self.chunks_processed - self.ASATime) < 600 and self.condition_dict['PT1'] == 0 and pulsing == 1:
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
                    hist, bin_edges = np.histogram(self.PulsCurrentBuffer, bins=5000, density=True)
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



    def pulsingV3(self, voltage_data, current_data, condition_dict):
            pulsing = 1 if np.max(self.meanCurrentAbs[-10:]) - np.min(self.meanCurrentAbs[-10:]) > 5 and condition_dict['IMO'] == 1 else 0

            if condition_dict['AON'] == 1 and (self.chunks_processed - self.ASATime) > 300 and self.kmeansFlag == 0 and pulsing == 1:
                self.CurrentMeanArray.append(self.meanCurrent[-1])
                # Collect data until PulsCurrentBuffer and PulsVoltageBuffer reach the desired size
                if len(self.PulsCurrentBuffer) < 100000:
                    self.PulsCurrentBuffer.extend(current_data)
                    self.PulsVoltageBuffer.extend(voltage_data)
                
                # Perform K-means clustering once buffer has enough data
                if len(self.PulsCurrentBuffer) >= 100000:
                    
                    # Combine current and voltage data into a 2D array for simultaneous K-means clustering
                    combined_data = np.column_stack((self.PulsCurrentBuffer[-100000:], self.PulsVoltageBuffer[-100000:]))
                    kmeans = KMeans(n_clusters=2, random_state=0).fit(combined_data)
                    centers = kmeans.cluster_centers_
                    labels = kmeans.labels_
                    
                    # Determine which center is upper plateau and which is lower, based on current values
                    if centers[0, 0] > centers[1, 0]:  # Comparing the current component
                        upper_cluster, lower_cluster = 0, 1
                    else:
                        upper_cluster, lower_cluster = 1, 0
                    
                    # Calculate t1 and t2 values based on cluster transitions
                    transitions = np.where(np.diff(labels) != 0)[0] + 1
                    t1_values, t2_values = [], []

                    for i in range(len(transitions) - 1):
                        period_labels = labels[transitions[i]:transitions[i + 1]]
                        if i % 2 == 0:  # Even index -> t1 interval (upper plateau)
                            t1 = np.sum(period_labels == upper_cluster) * 0.000025
                            t1_values.append(t1)
                        else:  # Odd index -> t2 interval (lower plateau)
                            t2 = np.sum(period_labels == lower_cluster) * 0.000025
                            t2_values.append(t2)

                    
                    # Set PI1, PI2, PV1, and PV2 from combined centers
                    self.condition_dict['PI1'] = float(round(centers[upper_cluster, 0], 2))  # Current plateau
                    self.condition_dict['PI2'] = float(round(centers[lower_cluster, 0], 2))
                    self.condition_dict['PV1'] = float(round(centers[upper_cluster, 1], 2))  # Voltage plateau
                    self.condition_dict['PV2'] = float(round(centers[lower_cluster, 1], 2))
                    self.condition_dict['PT1'] = float(round(np.mean(t1_values), 5) if t1_values else 0)
                    self.condition_dict['PT2'] = float(round(np.mean(t2_values), 5) if t2_values else 0)
                    self.kmeansFlag = 1

    def pulsingV2(self, voltage_data, current_data):
        # Parameters
        eps_current = 0.025  # Threshold for detecting flat regions in current
        eps_voltage = 0.05  # Threshold for detecting flat regions in voltage
        slope_current = 0.01
        denoise_length = 30  # Length of the blur filter for smoothing
        downsampling_factor = 2  # Downsampling factor for voltage data

        # Define blur filter
        blur_filter = np.ones(denoise_length) / denoise_length

        # State 1: Listening (Buffering)
        pulsing = 1 if np.max(self.meanCurrentAbs[-10:]) - np.min(self.meanCurrentAbs[-10:]) > 5 and self.condition_dict['IMO'] == 1 else 0
        
        if self.condition_dict['AON'] == 1 and (self.chunks_processed - self.ASATime) > 300 and self.kmeansFlag == 0 and pulsing == 1:
            # Append current_data and voltage_data to buffers
            self.PulsCurrentBuffer.extend(current_data[-1000:])
            self.PulsVoltageBuffer.extend(voltage_data[-1000:])

            # Check if buffer has enough data
            if len(self.PulsCurrentBuffer) >= 50000 and self.kmeansFlag == 0:
                # Extract the last 100000 data points
                current_buffer = np.array(self.PulsCurrentBuffer[-100000:][::downsampling_factor])
                voltage_buffer = np.array(self.PulsVoltageBuffer[-100000:][::downsampling_factor])

                # Compute threshold for current
                thresh = np.mean(current_buffer)
                self.thresh = thresh  # Store thresh for running mode
                sampling_interval = 0.000025

              # Detect crossings
                above_thresh = current_buffer > self.thresh
                crossings = np.diff(above_thresh.astype(int))

                # Identify indices of rising and falling edges
                rising_indices = np.where(crossings == 1)[0] + 1  # Crossing from below to above threshold
                falling_indices = np.where(crossings == -1)[0] + 1  # Crossing from above to below threshold

                #print(rising_indices, falling_indices)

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

    # Helper function (if not already defined)
    def separate_regions(self, data_array, mask):
        m0 = np.concatenate(([False], mask, [False]))
        idx = np.flatnonzero(m0[1:] != m0[:-1])
        return [data_array[idx[i]:idx[i+1]] for i in range(0, len(idx), 2)]




    def get_rolling_mean(self):
        return self.all_rolling_means    



            
    def reset(self):
        # Reset data buffers
        self.data_handler.reset()
        self.position_tracker.reset()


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
        self.meanToothrack = []
        
        #Arc On
        self.ArcOnCriteria = []        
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
        self.kmeansFlag = 0
        
        # Heat Input
        self.heat_input_list = []


        

        
        self.condition_dict = {'ASA': 0, 'AON': 0, 'ASL': 0, 'ASM': 0, 'AST': 0, 'ASF': 0, 'IMO': 0, 'POL': 0, 'AUA':0, 'TUR':0, 'GCI':0, 'GFR':0, 'ASQ':0, 'PT1':0, 'PT2':0, 'PI1':0, 'PI2':0, 'PV1':0, 'PV2':0}
        self.threshold = {'HFUL': 85, 'TSUL':35, 'TSUH':80, 'USLP':0.001, 'TAVE': 0.025, 'TRAN': 5}