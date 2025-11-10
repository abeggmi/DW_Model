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
    def __init__(self, technical_configuration, buffer_size=4000):
        self.technical_configuration = technical_configuration

        self.data_handler = DataHandler(buffer_size)
        self.position_tracker = PositionTracker(self.technical_configuration) 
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
            'turbulence': gas_coverage.turbulence,
            'gas_coverage': gas_coverage.gas_coverage,
            'gas_flow_rate': gas_coverage.gas_flow_rate, 
            'heat_input': thermal.heat_input
        }

        #State Machine
        self.time_elapsed = 0
        
        # Pulsing
        self.pulsing = 0
        
        # Orbital Localisation
        self.orbLoc = []
        
        self.condition_dict = {'ASA': 0, 'AON': 0, 'ASL': 0, 'ASM': 0, 'AST': 0, 'ASF': 0, 'IMO': 0, 'POL': 0, 'AUA':0, 'TUR':0, 'SPC':0, 'GCI':0, 'GFR':0, 'ASQ':0,'ASQT':0, 'PT1':0, 'PT2':0, 'PI1':0, 'PI2':0, 'PV1':0, 'PV2':0}
        self.threshold = {'HFUL': 85, 'TSUL':35, 'TSUH':80, 'USLP':0.001, 'TAVE': 0.015, 'TRAN': 5}
        self.stats_dict = {}
        self.specification = {}

        self.reset()
        self._debug_initializer = 2
        self._debug_values = {}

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
    def z_axis_calib(self):
        """Get the current z_axis_calib from PositionTracker."""
        return self.position_tracker.z_axis_calib

    @z_axis_calib.setter
    def z_axis_calib(self, value):
        """Set the current z_axis_calib in PositionTracker."""
        self.position_tracker.z_axis_calib = value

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
    def loc(self):
        """Get the current location from PositionTracker."""
        return self.position_tracker.loc

    @loc.setter
    def loc(self, value):
        """Set the current location in PositionTracker."""
        self.position_tracker.loc = value


    def run(self, voltage_data=None, current_data=None, toothrack_data=None, z_axis_data=None, ground_data=None,
            orb_voltage_data=None, orb_switch_data=None, orb_tacho_data=None):
      
        # Update data buffers using DataHandler
        self.data_handler.update_buffers(
            voltage_data=voltage_data,
            current_data=current_data,
            toothrack_data=toothrack_data,
            z_axis_data=z_axis_data,
            ground_data=ground_data,
            orb_voltage_data=orb_voltage_data,
            orb_switch_data=orb_switch_data,
            orb_tacho_data=orb_tacho_data
        )
        
        self.time_ticker()
        self.update_metrics()
        #self._check_buffers()

        self.voltage_buffer = np.array(self.data_handler.voltage_buffer)
        self.current_buffer = np.array(self.data_handler.current_buffer)
        self.toothrack_buffer = np.array(self.data_handler.toothrack_buffer)
        self.z_axis_buffer = np.array(self.data_handler.z_axis_buffer)
        self.ground_buffer = np.array(self.data_handler.ground_buffer)
        self.orb_voltage_buffer = np.array(self.data_handler.orb_voltage_buffer)
        self.orb_tacho_buffer = np.array(self.data_handler.orb_tacho_buffer)
        self.orb_switch_buffer = np.array(self.data_handler.orb_switch_buffer)
        
        self.position_tracker.position(toothrack_data, self.condition_dict)
        self.position_tracker.local_velocity(self.chunks_processed_loc)
        self.position_tracker.weldhead_movement_detection(self._mean_toothrack, threshold_trend=self.technical_configuration['welding']['movement_threshold'])
        #self.position_tracker.process_z_axis_data(self.z_axis_buffer, self.voltage_buffer[-1000:], self.condition_dict)
        self.position_tracker.process_z_axis_data(self.z_axis_buffer, self.ground_buffer, self.voltage_buffer[-1000:], self.condition_dict)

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
    
    def _check_buffers(self):
        relevant_buffers = {}
        buffers_grown = False
        for key, value in self._debug_values.items():
            if value is not None:
                self._debug_lengths[key].append(len(value))

            if len(self._debug_lengths[key]) > self._debug_initializer and self._debug_lengths[key][-1] > self._debug_lengths[key][-2]:
                relevant_buffers[key] = self._debug_lengths[key][-1]
                buffers_grown = True

        if buffers_grown:
            print(relevant_buffers)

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
            'turbulence': {},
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
        for spec in specification['parameter']:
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
            self._mean_voltage.append(np.mean(voltage_chunk))
            self._mean_voltage_abs.append(np.mean(np.abs(voltage_chunk)))
            self._voltage_downsample = voltage_chunk[::10]
            self._voltage_std.append(np.std(voltage_chunk[::10]))
        else:
            # Handle case when no data is available
            self._mean_voltage.append(0)
            self._mean_voltage_abs.append(0)
            self._voltage_downsample = np.array([])
            self._voltage_std.append(0)

        # Calculate metrics for current
        if current_chunk.size > 0:
            self._mean_current.append(np.mean(current_chunk))
            self._mean_current_abs.append(np.mean(np.abs(current_chunk)))
            self._current_downsample = current_chunk[::10]
        else:
            # Handle case when no data is available
            self._mean_current.append(0)
            self._mean_current_abs.append(0)
            self._current_downsample = np.array([])

        # Calculate metrics for toothrack
        if toothrack_buffer.size > 0:
            self._mean_toothrack.append(np.mean(toothrack_buffer))
        else:
            self._mean_toothrack.append(0)

        # Update _arc_attempt_track based on ASA condition
        if self.condition_dict.get('ASA', 0) == 1:
            self._arc_attempt_track += 1
            
    def reset(self):
        # Reset data buffers
        self.data_handler.reset()
        self.position_tracker.reset()
        self.state_machine.reset()

        #Global Metrics
        self._mean_voltage = deque(maxlen=20)
        self._mean_voltage_abs = deque(maxlen=10)
        self._mean_current = deque(maxlen=50)
        self._mean_current_abs = deque(maxlen=10)
        self._voltage_downsample = None
        self._current_downsample = None

        #Arc Start Time 
        self.HFStartDetect = 0 

        #Turbulence
        self._mean_array = deque(maxlen=100)
        self._range_array = deque(maxlen=100)
        self._turbulence_times = deque(maxlen=5)
        
        #Arc Quality
        self.samples_needed_for_roc = 2000        
        self.state = "listening_ignition"
        self.ind_asq = 0

        # Pulsing
        self.hasProcessedVoltages = False
        self.thresh = 0
        self.pulsing = 0

        # Initialize additional variables for real-time mode
        self.last_pulse_type = None  # 'rising' or 'falling'
        self.last_pulse_start_index = None

        #Z-axis calculation
        self.sensor_slope = 10.4  # Calibration slope
        self.Z_axis_min = None
        self.calibration_times = 0

        # Initialize variables
        self.num_samples = None
        self.position_status = 0
        self.velocity_status = 0
        self.position_change = 0
        self.chunks_processed_loc = 0  
        self.last_step_index = 0
        # Velocity
        self.last_step_index = -1
        
        self.condition_dict = {'ASA': 0, 'AON': 0, 'ASL': 0, 'ASM': 0, 'AST': 0, 'ASF': 0, 'IMO': 0, 'POL': 0, 'AUA':0, 'TUR':0, 'SPC':0, 'GCI':0, 'GFR':0, 'ASQ':0,'ASQT':0, 'PT1':0, 'PT2':0, 'PI1':0, 'PI2':0, 'PV1':0, 'PV2':0}
        self.threshold = {'HFUL': 85, 'TSUL':35, 'TSUH':80, 'USLP':0.001, 'TAVE': 0.015, 'TRAN': 5}

        self.on_weld_finished()

        self._debug_values = {
            "self._mean_voltage": self._mean_voltage,
            "self._mean_voltage_abs": self._mean_voltage_abs,
            "self._mean_current": self._mean_current,
            "self._mean_current_abs": self._mean_current_abs,
            "self._voltage_downsample": self._voltage_downsample,
            "self._current_downsample": self._current_downsample,
            "self._mean_array": self._mean_array,
            "self._range_array": self._range_array,
            "self._turbulence_times": self._turbulence_times,
            "self.ASA_Criteria": self.ASA_Criteria,
            "self.PulsingZeroCrossing": self.PulsingZeroCrossing,
            "self.CurrentMeanArray": self.CurrentMeanArray,
            "self._puls_voltage_buffer": self._puls_voltage_buffer,
            "self._puls_current_buffer": self._puls_current_buffer,
            "self.diff_voltage": self.diff_voltage,
            "self.start_voltage": self.start_voltage,
            "self._voltage_std": self._voltage_std,
            "self._mean_toothrack": self._mean_toothrack,
            "self._arc_on_criteria": self._arc_on_criteria,
            "self._slope_criteria": self._slope_criteria,
            "self._current_sign": self._current_sign,
            "self._gas_flow_criteria": self._gas_flow_criteria,
            "self.heat_input_list": self.heat_input_list
        }
        self._debug_lengths = {}
        for key in self._debug_values.keys():
            self._debug_lengths[key] = []


    def on_weld_finished(self):
        self.StartTime = 0
        self.ASATime = 0
        self.peak_detected = False
        self.voltage_below_35_time = None
        self.rate_of_change_calculated = False
        self.voltage_data_accumulated = np.array([], dtype=float)
        self.ASA_Criteria = deque(maxlen=3)
        self.chunks_processed = 0
        self.PulsingZeroCrossing = []
        self.CurrentMeanArray = []
        self.mean_dist_value = 0
        self._puls_voltage_buffer = deque(maxlen=50000)
        self._puls_current_buffer = deque(maxlen=50000)
        self.Z_axis_State = None
        self.Z_axis_min = None
        self.positionFlag = 0
        self.period_time_detrended = 0
        self.positionFlagCollect = 0
        self.kmeansFlag = 0
        self.ignition_voltage_state = None
        self.analyse_counter = 0
        self.diff_voltage = []
        self.start_voltage = []
        
        #Arc Quality
        self.peak_detected = False
        self.voltage_below_35_time = None
        self.rate_of_change_calculated = False
        self.voltage_data_accumulated = np.array([], dtype=float)
        self.samples_needed_for_roc = 2000        
        self.state = "listening_ignition"
        self.ind_asq = 0
        
        self._arc_attempt_track = 0
        self._voltage_std = deque(maxlen=50)
        self._mean_toothrack = deque(maxlen=5)
        self._arc_on_criteria = deque(maxlen=10)
        self._slope_criteria = deque(maxlen=30)
        self._current_sign = deque(maxlen=5)
        self._gas_flow_criteria = deque(maxlen=20)
        self.heat_input_list = deque(maxlen=400)  # 10 s of heat data

        self.AVC_Touch = 0
        self.calibration_times = 0
        keys_to_reset = ['AON', 'ASM', 'ASA', 'ASL', 'ASF', 'AST', 'IMO', 'TUR', 'POL', 'AUA', 'GFR', 'GCI', 'ASQ', 'ASQT', 'PT1', 'PT2', 'PI1', 'PI2','PV1','PV2']
        for key in keys_to_reset:
            self.condition_dict[key] = 0       