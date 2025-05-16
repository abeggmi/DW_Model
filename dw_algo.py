from collections import deque
import numpy as np
import bisect
from sklearn.cluster import KMeans

from DW_Model.data_handler import DataHandler
from DW_Model.position_tracker import PositionTracker
from DW_Model.welding_state import WeldingStateMachine

from DW_Model.conditions import arc_start, arc_stability, weld_stats, gas_coverage, thermal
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
            'arc_touch_start_quality': arc_start.arc_touch_start_quality,
            'arc_stable': arc_stability.arc_stable,
            'arc_voltage': arc_stability.arc_voltage,
            'arc_off': arc_stability.arc_off,
            'arc_start_failure': arc_start.arc_start_failure,
            'acdc': weld_stats.acdc,
            'polarity': weld_stats.polarity,
            'pulsing': weld_stats.pulsing,
            'specification': weld_stats.in_specification,
            'turbulencePulse': gas_coverage.turbulencePulse,
            'gas_coverage': gas_coverage.gas_coverage,
            'gas_flow_rate': gas_coverage.gas_flow_rate, 
            'heat_input': thermal.heat_input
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

        #Arc touch start Quality
        self.ignition_voltage_state = None
        self.analyse_counter = 0
        self.diff_voltage = []
        self.start_voltage = []
        self.candidate_indices = []
        
        # Pulsing
        self.chunks_processed = 0
        self.pulsing = 0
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
        # Initialize additional variables for real-time mode
        self.last_pulse_type = None  # 'rising' or 'falling'
        self.last_pulse_start_index = None
        self.high_durations = []
        self.low_durations = []

        # Heat Input
        self.heat_input_list = []
        self.ZCalib = np.array([])
        self.Z_axis_calib = np.array([]) 
        self.sensor_slope = 10.4  # Calibration slope
        self.Z_axis_min = None
        self.Z_axis_State = None
        self.Z_axis_b_values = np.array([])
        self.calibration_times = 0
        self.Z_axis_b = np.array([])
        self.AVC_Touch = 0
        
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
        # Initialize additional variables for real-time mode
        self.last_pulse_type = None  # 'rising' or 'falling'
        self.last_pulse_start_index = None
        self.high_durations = []
        self.low_durations = []

        # Heat Input
        self.heat_input_list = []
        
        
        # Orbital Localisation
        self.orbLoc = []
        
        self.condition_dict = {'ASA': 0, 'AON': 0, 'ASL': 0, 'ASM': 0, 'AST': 0, 'ASF': 0, 'IMO': 0, 'POL': 0, 'AUA':0, 'TUR':0, 'SPC':0, 'GCI':0, 'GFR':0, 'ASQ':0,'ASQT':0, 'PT1':0, 'PT2':0, 'PI1':0, 'PI2':0, 'PV1':0, 'PV2':0}
        self.threshold = {'HFUL': 85, 'TSUL':35, 'TSUH':80, 'USLP':0.001, 'TAVE': 0.015, 'TRAN': 5}
        self.stats_dict = {}
        self.specification = {}


    # Manual Properties
    @property
    def position_status(self):
        """Get the current position status from PositionTracker."""
        return self.position_tracker.position_status

    @position_status.setter
    def position_status(self, value):
        """Set the current position status in PositionTracker."""
        self.position_tracker.position_status = value

    @property
    def velocity_status(self):
        """Get the current velocity status from PositionTracker."""
        return self.position_tracker.velocity_status

    @velocity_status.setter
    def velocity_status(self, value):
        """Set the current velocity status in PositionTracker."""
        self.position_tracker.velocity_status = value

    @property
    def AVC_Touch(self):
        """Get the current AVC_Touch from PositionTracker."""
        return self.position_tracker.AVC_Touch

    @AVC_Touch.setter
    def AVC_Touch(self, value):
        """Set the current AVC_Touch in PositionTracker."""
        self.position_tracker.AVC_Touch = value

    @property
    def Z_axis_calib(self):
        """Get the current Z_axis_calib from PositionTracker."""
        return self.position_tracker.Z_axis_calib

    @Z_axis_calib.setter
    def Z_axis_calib(self, value):
        """Set the current Z_axis_calib in PositionTracker."""
        self.position_tracker.Z_axis_calib = value

    @property
    def movement_status(self):
        """Get the current movement_status from PositionTracker."""
        return self.position_tracker.movement_status

    @movement_status.setter
    def movement_status(self, value):
        """Set the current movement_status in PositionTracker."""
        self.position_tracker.movement_status = value

    @property
    def velocity_list(self):
        """Get the current velocity_list from PositionTracker."""
        return self.position_tracker.velocity_list

    @velocity_list.setter
    def velocity_list(self, value):
        """Set the current velocity_list in PositionTracker."""
        self.position_tracker.velocity_list = value

    @property
    def Loc(self):
        """Get the current velocity_list from PositionTracker."""
        return self.position_tracker.Loc

    @Loc.setter
    def Loc(self, value):
        """Set the current velocity_list in PositionTracker."""
        self.position_tracker.Loc = value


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
            'arc_touch_start_quality': {'voltage_data': self.voltage_buffer[-1000:]},
            'turbulencePulse': {},
            'gas_coverage': {},
            'gas_flow_rate': {},
            'turbulence': {},
            'arc_off': {},
            'heat_input': {},
            'acdc': {'current_data': self.current_buffer[-1000:]},
            'polarity': {},
            'pulsing': {
                'voltage_data': self.voltage_buffer[-1000:],
                'current_data': self.current_buffer[-1000:]
            },
            'specification': {},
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

    def set_specification(self, specification):
        self.specification.clear()
        for spec in specification:
            print(spec)
            self.specification[spec['name']] = {
                'enabled': bool(spec['active']),
                'value': float(spec['expected_value']),
                'precision': float(spec['required_precision'])
            }
        print(self.specification)

    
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

    def get_rolling_mean(self):
        return self.all_rolling_means    
            
    def reset(self):
        # Reset data buffers
        self.data_handler.reset()
        self.position_tracker.reset()
        self.state_machine.reset()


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
        
        #Arc touch start Quality
        self.ignition_voltage_state = None
        self.analyse_counter = 0
        self.diff_voltage = []
        self.start_voltage = []
        self.candidate_indices = []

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

        # Initialize additional variables for real-time mode
        self.last_pulse_type = None  # 'rising' or 'falling'
        self.last_pulse_start_index = None
        self.high_durations = []
        self.low_durations = []
        
        # Heat Input
        self.heat_input_list = []

        #Z-axis calculation
        self.ZCalib = np.array([])
        self.Z_axis_calib = np.array([]) 
        self.sensor_slope = 10.4  # Calibration slope
        self.Z_axis_min = None
        self.Z_axis_State = None
        self.Z_axis_b_values = np.array([])
        self.calibration_times = 0
        self.Z_axis_b = np.array([])
        self.AVC_Touch = 0

        # Initialize variables
        self.init_pos_buffer = []
        self.positionFlag = 0
        self.mean_dist_value = 0
        self.Loc = []
        self.period_time_detrended = 0
        self.positionFlagCollect = 0
        self.num_samples = None
        self.movement_status = []
        self.position_status = 0
        self.velocity_status = 0
        self.position_change = 0
        self.chunks_processed_loc = 0  
        self.last_step_index = 0       
        self.velocity_list = []        

        # Velocity
        self.last_step_index = -1
        self.velocity_list = []

        
        self.condition_dict = {'ASA': 0, 'AON': 0, 'ASL': 0, 'ASM': 0, 'AST': 0, 'ASF': 0, 'IMO': 0, 'POL': 0, 'AUA':0, 'TUR':0, 'SPC':0, 'GCI':0, 'GFR':0, 'ASQ':0,'ASQT':0, 'PT1':0, 'PT2':0, 'PI1':0, 'PI2':0, 'PV1':0, 'PV2':0}
        self.threshold = {'HFUL': 85, 'TSUL':35, 'TSUH':80, 'USLP':0.001, 'TAVE': 0.015, 'TRAN': 5}


    def on_weld_finished(self):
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
        self.PulsVoltageBuffer = []
        self.PulsCurrentBuffer = []
        self.init_pos_buffer = []
        self.positionFlag = 0
        self.period_time_detrended = 0
        self.positionFlagCollect = 0
        self.kmeansFlag = 0
        self.ignition_voltage_state = None
        self.analyse_counter = 0
        self.diff_voltage = []
        self.start_voltage = []
        self.candidate_indices = []
        
        
        self.ArcAttemptTrack = []
        self.VoltageStd = []
        self.maxVoltageValue = []
        self.minVoltageValue = []
        self.meanToothrack = []
        self.ArcOnCriteria = []
        self.Slope_Criteria = []
        self.CurrentSign = []
        self.GasFlowCriteria = []
        self.PulsOvershootMax = []
        self.PulsOvershootMin = []
        self.PulsUndershootMax = []
        self.PulsUndershootMin = []
        self.PulsCrossingUpwards = []
        self.PulsCrossingDownwards = []
        self.PulsCrossingUpwardsVoltage = []
        self.PulsCrossingDownwardsVoltage = []
        self.high_durations = []
        self.low_durations = []
        self.heat_input_list = []
        self.movement_status = []
        self.velocity_list = []

        self.position_tracker.reset()
      
        self.ZCalib = np.array([])
        self.AVC_Touch = 0 
        self.Z_axis_min = None
        self.Z_axis_State = None
        self.Z_axis_b_values = np.array([])
        self.calibration_times = 0

        keys_to_reset = ['AON', 'ASM', 'ASA', 'ASL', 'ASF', 'AST', 'IMO', 'TUR', 'POL', 'AUA', 'GFR', 'GCI', 'ASQ', 'ASQT', 'PT1', 'PT2', 'PI1', 'PI2','PV1','PV2']
        for key in keys_to_reset:
            self.condition_dict[key] = 0    