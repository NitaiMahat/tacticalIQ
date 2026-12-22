# Metrica Game 1 preliminary audit



Command ` .venv/bin/python scripts/inspect_dataset.py`

Environment `macOS-26.7.3-arm64-arm-64bit`, Python 3.12.16, pandas 3.1.2.

Provider documents normalized coordinates, top-left origin, positive x right and y down, 105 × 68 m pitch. [Source](https://github.com/metrica-sports/sample-data).



## Sample_Game_1_RawEventsData.csv



Rows/columns: (1745, 14); bytes: 139446

Types: `{'Team': <StringDtype(storage='python', na_value=nan)>, 'Type': <StringDtype(storage='python', na_value=nan)>, 'Subtype': <StringDtype(storage='python', na_value=nan)>, 'Period': dtype('int64'), 'Start Frame': dtype('int64'), 'Start Time [s]': dtype('float64'), 'End Frame': dtype('int64'), 'End Time [s]': dtype('float64'), 'From': <StringDtype(storage='python', na_value=nan)>, 'To': <StringDtype(storage='python', na_value=nan)>, 'Start X': dtype('float64'), 'Start Y': dtype('float64'), 'End X': dtype('float64'), 'End Y': dtype('float64')}`

Preview: `[{'Team': 'Away', 'Type': 'SET PIECE', 'Subtype': 'KICK OFF', 'Period': 1, 'Start Frame': 1, 'Start Time [s]': 0.04, 'End Frame': 0, 'End Time [s]': 0.0, 'From': 'Player19', 'To': nan, 'Start X': nan, 'Start Y': nan, 'End X': nan, 'End Y': nan}]`

Duplicate rows: 0

Team: `{'Home': 917, 'Away': 828}`

Type: `{'PASS': 799, 'RECOVERY': 278, 'BALL LOST': 257, 'CHALLENGE': 233, 'SET PIECE': 77, 'BALL OUT': 51, 'SHOT': 24, 'FAULT RECEIVED': 22, 'CARD': 4}`

Subtype: `{nan: 953, 'INTERCEPTION': 290, 'THEFT': 44, 'HEAD': 37, 'TACKLE-WON': 37, 'FREE KICK': 32, 'TACKLE-LOST': 29, 'THROW IN': 28, 'AERIAL-WON': 27, 'GROUND-WON': 26, 'AERIAL-LOST': 22, 'GROUND-LOST': 21, 'GOAL KICK': 17, 'TACKLE-FAULT-LOST': 17, 'TACKLE-FAULT-WON': 16, 'CROSS-INTERCEPTION': 14, 'CORNER KICK': 11, 'CLEARANCE': 11, 'GROUND-FAULT-WON': 10, 'OFF TARGET-OUT': 9, 'GROUND-FAULT-LOST': 8, 'SAVED': 7, 'KICK OFF': 6, 'GROUND': 6, 'HEAD-INTERCEPTION': 5, 'CROSS': 5, 'GOAL KICK-INTERCEPTION': 5, 'ON TARGET-SAVED': 5, 'AERIAL-FAULT-LOST': 4, 'AERIAL-FAULT-WON': 4, 'HEAD-CLEARANCE': 4, 'YELLOW': 4, 'DEEP BALL': 3, 'FORCED': 3, 'BLOCKED': 3, 'HEAD-OFF TARGET-OUT': 2, 'HEAD-ON TARGET-SAVED': 2, 'TACKLE-ADVANTAGE-LOST': 2, 'TACKLE-ADVANTAGE-WON': 2, 'ON TARGET-GOAL': 2, 'HEAD-ON TARGET-GOAL': 1, 'HEAD-FORCED': 1, 'DRIBBLE-WON': 1, 'OFFSIDE': 1, 'THROUGH BALL-DEEP BALL': 1, 'GROUND-ADVANTAGE-LOST': 1, 'END HALF': 1, 'HEAD-WOODWORK-OUT': 1, 'WOODWORK-GOAL': 1, 'WOODWORK': 1, 'REFEREE HIT': 1, 'OFF TARGET': 1}`

Start Frame range: 1–143622

Start Time [s] range: 0.04–5744.88

End Frame range: 0–143630

End Time [s] range: 0.0–5745.2

Start X range: 0.0–1.01

Start Y range: -0.02–1.01

End X range: -0.05–1.06

End Y range: -0.04–1.04

Missing counts: `{'Team': 0, 'Type': 0, 'Subtype': 953, 'Period': 0, 'Start Frame': 0, 'Start Time [s]': 0, 'End Frame': 0, 'End Time [s]': 0, 'From': 0, 'To': 946, 'Start X': 81, 'Start Y': 81, 'End X': 636, 'End Y': 636}`

Missing percentages: `{'Team': 0.0, 'Type': 0.0, 'Subtype': 54.613, 'Period': 0.0, 'Start Frame': 0.0, 'Start Time [s]': 0.0, 'End Frame': 0.0, 'End Time [s]': 0.0, 'From': 0.0, 'To': 54.212, 'Start X': 4.642, 'Start Y': 4.642, 'End X': 36.447, 'End Y': 36.447}`

Empty columns: []



## Sample_Game_1_RawTrackingData_Away_Team.csv



Rows/columns: (145006, 33); bytes: 32782073

Raw headers: `[['', '', '', 'Away', '', 'Away', '', 'Away', '', 'Away', '', 'Away', '', 'Away', '', 'Away', '', 'Away', '', 'Away', '', 'Away', '', 'Away', '', 'Away', '', 'Away', '', 'Away', '', 'Away', ''], ['', '', '', '25', '', '15', '', '16', '', '17', '', '18', '', '19', '', '20', '', '21', '', '22', '', '23', '', '24', '', '26', '', '27', '', '28', '', '', ''], ['Period', 'Frame', 'Time [s]', 'Player25', '', 'Player15', '', 'Player16', '', 'Player17', '', 'Player18', '', 'Player19', '', 'Player20', '', 'Player21', '', 'Player22', '', 'Player23', '', 'Player24', '', 'Player26', '', 'Player27', '', 'Player28', '', 'Ball', '']]`

Types: `{'Period': dtype('int64'), 'Frame': dtype('int64'), 'Time [s]': dtype('float64'), 'Player25_x': dtype('float64'), 'Player25_y': dtype('float64'), 'Player15_x': dtype('float64'), 'Player15_y': dtype('float64'), 'Player16_x': dtype('float64'), 'Player16_y': dtype('float64'), 'Player17_x': dtype('float64'), 'Player17_y': dtype('float64'), 'Player18_x': dtype('float64'), 'Player18_y': dtype('float64'), 'Player19_x': dtype('float64'), 'Player19_y': dtype('float64'), 'Player20_x': dtype('float64'), 'Player20_y': dtype('float64'), 'Player21_x': dtype('float64'), 'Player21_y': dtype('float64'), 'Player22_x': dtype('float64'), 'Player22_y': dtype('float64'), 'Player23_x': dtype('float64'), 'Player23_y': dtype('float64'), 'Player24_x': dtype('float64'), 'Player24_y': dtype('float64'), 'Player26_x': dtype('float64'), 'Player26_y': dtype('float64'), 'Player27_x': dtype('float64'), 'Player27_y': dtype('float64'), 'Player28_x': dtype('float64'), 'Player28_y': dtype('float64'), 'Ball_x': dtype('float64'), 'Ball_y': dtype('float64')}`

Preview: `[{'Period': 1, 'Frame': 1, 'Time [s]': 0.04, 'Player25_x': 0.90509, 'Player25_y': 0.47462, 'Player15_x': 0.58393, 'Player15_y': 0.20794, 'Player16_x': 0.67658, 'Player16_y': 0.4671, 'Player17_x': 0.6731, 'Player17_y': 0.76476, 'Player18_x': 0.40783, 'Player18_y': 0.61525, 'Player19_x': 0.45472, 'Player19_y': 0.38709, 'Player20_x': 0.5596, 'Player20_y': 0.67775, 'Player21_x': 0.55243, 'Player21_y': 0.43269, 'Player22_x': 0.50067, 'Player22_y': 0.94322, 'Player23_x': 0.43693, 'Player23_y': 0.05002, 'Player24_x': 0.37833, 'Player24_y': 0.27383, 'Player26_x': nan, 'Player26_y': nan, 'Player27_x': nan, 'Player27_y': nan, 'Player28_x': nan, 'Player28_y': nan, 'Ball_x': 0.45472, 'Ball_y': 0.38709}]`

Duplicate rows: 0

Duplicate frame IDs: 0

Period 1: frames 1–71268, time 0.04–2850.72, median interval 0.04 s (25 Hz), missing frame IDs 0, interval counts `{0.04: 71267}`

Period 2: frames 71269–145006, time 2850.76–5800.24, median interval 0.04 s (25 Hz), missing frame IDs 0, interval counts `{0.04: 73737}`

Global time range: 0.04–5800.24

Period starts: `[{'Period': 1, 'Frame': 1, 'Time [s]': 0.04}, {'Period': 2, 'Frame': 71269, 'Time [s]': 2850.76}]`

Nonpositive timestamp changes: 0

Player identifiers (14): ['Player25', 'Player15', 'Player16', 'Player17', 'Player18', 'Player19', 'Player20', 'Player21', 'Player22', 'Player23', 'Player24', 'Player26', 'Player27', 'Player28']

Player25: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 3262, ranges `{'Player25_x': {'min': -0.02443, 'max': 1.02929}, 'Player25_y': {'min': 0.18317, 'max': 0.98746}}`, first/last recorded frame 1–145006

Player15: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 655, ranges `{'Player15_x': {'min': -0.00566, 'max': 1.01467}, 'Player15_y': {'min': -0.02518, 'max': 1.05}}`, first/last recorded frame 1–145006

Player16: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 637, ranges `{'Player16_x': {'min': -0.01293, 'max': 0.99254}, 'Player16_y': {'min': 0.10854, 'max': 1.01075}}`, first/last recorded frame 1–145006

Player17: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 1306, ranges `{'Player17_x': {'min': -0.01038, 'max': 1.01779}, 'Player17_y': {'min': 0.00887, 'max': 1.05}}`, first/last recorded frame 1–145006

Player18: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 718, ranges `{'Player18_x': {'min': 0.02959, 'max': 1.00507}, 'Player18_y': {'min': -0.02474, 'max': 1.01354}}`, first/last recorded frame 1–145006

Player19: complete 119381, incomplete 25625, only one coordinate 0, invalid numeric 0, outside [0,1] 147, ranges `{'Player19_x': {'min': 0.05278, 'max': 1.00389}, 'Player19_y': {'min': 0.00552, 'max': 1.00374}}`, first/last recorded frame 1–119381

Player20: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 93, ranges `{'Player20_x': {'min': -0.00281, 'max': 1.01038}, 'Player20_y': {'min': 0.00168, 'max': 0.99505}}`, first/last recorded frame 1–145006

Player21: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 1173, ranges `{'Player21_x': {'min': -0.01203, 'max': 0.98652}, 'Player21_y': {'min': 0.00237, 'max': 1.04095}}`, first/last recorded frame 1–145006

Player22: complete 106869, incomplete 38137, only one coordinate 0, invalid numeric 0, outside [0,1] 3493, ranges `{'Player22_x': {'min': 0.00843, 'max': 1.02241}, 'Player22_y': {'min': -0.05, 'max': 1.05}}`, first/last recorded frame 1–106869

Player23: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 227, ranges `{'Player23_x': {'min': -0.00856, 'max': 1.00065}, 'Player23_y': {'min': -0.02376, 'max': 1.01141}}`, first/last recorded frame 1–145006

Player24: complete 106599, incomplete 38407, only one coordinate 0, invalid numeric 0, outside [0,1] 145, ranges `{'Player24_x': {'min': -0.01626, 'max': 0.98028}, 'Player24_y': {'min': 0.02528, 'max': 1.0038}}`, first/last recorded frame 1–106599

Player26: complete 38408, incomplete 106598, only one coordinate 0, invalid numeric 0, outside [0,1] 54, ranges `{'Player26_x': {'min': 0.14313, 'max': 1.00779}, 'Player26_y': {'min': 0.09069, 'max': 0.9901}}`, first/last recorded frame 106599–145006

Player27: complete 38138, incomplete 106868, only one coordinate 0, invalid numeric 0, outside [0,1] 122, ranges `{'Player27_x': {'min': 0.08045, 'max': 1.00961}, 'Player27_y': {'min': -0.01841, 'max': 0.97552}}`, first/last recorded frame 106869–145006

Player28: complete 25626, incomplete 119380, only one coordinate 0, invalid numeric 0, outside [0,1] 0, ranges `{'Player28_x': {'min': 0.10823, 'max': 0.9144}, 'Player28_y': {'min': 0.06776, 'max': 0.98514}}`, first/last recorded frame 119381–145006

Ball: complete 88251, incomplete 56755, only one coordinate 0, invalid numeric 0, outside [0,1] 2423, ranges `{'Ball_x': {'min': -0.04548, 'max': 1.05996}, 'Ball_y': {'min': -0.03991, 'max': 1.03782}}`, first/last recorded frame 1–143630

Player x range: -0.02443–1.02929

Player y range: -0.05–1.05

Complete player pairs per frame: `{11: 145003, 12: 3}`

Incomplete pairs can include inactive players or unobserved positions. Participation intervals require investigation.

Missing counts: `{'Period': 0, 'Frame': 0, 'Time [s]': 0, 'Player25_x': 0, 'Player25_y': 0, 'Player15_x': 0, 'Player15_y': 0, 'Player16_x': 0, 'Player16_y': 0, 'Player17_x': 0, 'Player17_y': 0, 'Player18_x': 0, 'Player18_y': 0, 'Player19_x': 25625, 'Player19_y': 25625, 'Player20_x': 0, 'Player20_y': 0, 'Player21_x': 0, 'Player21_y': 0, 'Player22_x': 38137, 'Player22_y': 38137, 'Player23_x': 0, 'Player23_y': 0, 'Player24_x': 38407, 'Player24_y': 38407, 'Player26_x': 106598, 'Player26_y': 106598, 'Player27_x': 106868, 'Player27_y': 106868, 'Player28_x': 119380, 'Player28_y': 119380, 'Ball_x': 56755, 'Ball_y': 56755}`

Missing percentages: `{'Period': 0.0, 'Frame': 0.0, 'Time [s]': 0.0, 'Player25_x': 0.0, 'Player25_y': 0.0, 'Player15_x': 0.0, 'Player15_y': 0.0, 'Player16_x': 0.0, 'Player16_y': 0.0, 'Player17_x': 0.0, 'Player17_y': 0.0, 'Player18_x': 0.0, 'Player18_y': 0.0, 'Player19_x': 17.672, 'Player19_y': 17.672, 'Player20_x': 0.0, 'Player20_y': 0.0, 'Player21_x': 0.0, 'Player21_y': 0.0, 'Player22_x': 26.3, 'Player22_y': 26.3, 'Player23_x': 0.0, 'Player23_y': 0.0, 'Player24_x': 26.486, 'Player24_y': 26.486, 'Player26_x': 73.513, 'Player26_y': 73.513, 'Player27_x': 73.699, 'Player27_y': 73.699, 'Player28_x': 82.328, 'Player28_y': 82.328, 'Ball_x': 39.14, 'Ball_y': 39.14}`

Empty columns: []



## Sample_Game_1_RawTrackingData_Home_Team.csv



Rows/columns: (145006, 33); bytes: 32782961

Raw headers: `[['', '', '', 'Home', '', 'Home', '', 'Home', '', 'Home', '', 'Home', '', 'Home', '', 'Home', '', 'Home', '', 'Home', '', 'Home', '', 'Home', '', 'Home', '', 'Home', '', 'Home', '', '', ''], ['', '', '', '11', '', '1', '', '2', '', '3', '', '4', '', '5', '', '6', '', '7', '', '8', '', '9', '', '10', '', '12', '', '13', '', '14', '', '', ''], ['Period', 'Frame', 'Time [s]', 'Player11', '', 'Player1', '', 'Player2', '', 'Player3', '', 'Player4', '', 'Player5', '', 'Player6', '', 'Player7', '', 'Player8', '', 'Player9', '', 'Player10', '', 'Player12', '', 'Player13', '', 'Player14', '', 'Ball', '']]`

Types: `{'Period': dtype('int64'), 'Frame': dtype('int64'), 'Time [s]': dtype('float64'), 'Player11_x': dtype('float64'), 'Player11_y': dtype('float64'), 'Player1_x': dtype('float64'), 'Player1_y': dtype('float64'), 'Player2_x': dtype('float64'), 'Player2_y': dtype('float64'), 'Player3_x': dtype('float64'), 'Player3_y': dtype('float64'), 'Player4_x': dtype('float64'), 'Player4_y': dtype('float64'), 'Player5_x': dtype('float64'), 'Player5_y': dtype('float64'), 'Player6_x': dtype('float64'), 'Player6_y': dtype('float64'), 'Player7_x': dtype('float64'), 'Player7_y': dtype('float64'), 'Player8_x': dtype('float64'), 'Player8_y': dtype('float64'), 'Player9_x': dtype('float64'), 'Player9_y': dtype('float64'), 'Player10_x': dtype('float64'), 'Player10_y': dtype('float64'), 'Player12_x': dtype('float64'), 'Player12_y': dtype('float64'), 'Player13_x': dtype('float64'), 'Player13_y': dtype('float64'), 'Player14_x': dtype('float64'), 'Player14_y': dtype('float64'), 'Ball_x': dtype('float64'), 'Ball_y': dtype('float64')}`

Preview: `[{'Period': 1, 'Frame': 1, 'Time [s]': 0.04, 'Player11_x': 0.00082, 'Player11_y': 0.48238, 'Player1_x': 0.32648, 'Player1_y': 0.65322, 'Player2_x': 0.33701, 'Player2_y': 0.48863, 'Player3_x': 0.30927, 'Player3_y': 0.35529, 'Player4_x': 0.32137, 'Player4_y': 0.21262, 'Player5_x': 0.41094, 'Player5_y': 0.72589, 'Player6_x': 0.41698, 'Player6_y': 0.47843, 'Player7_x': 0.39125, 'Player7_y': 0.3255, 'Player8_x': 0.45388, 'Player8_y': 0.21174, 'Player9_x': 0.52697, 'Player9_y': 0.3798, 'Player10_x': 0.55243, 'Player10_y': 0.43269, 'Player12_x': nan, 'Player12_y': nan, 'Player13_x': nan, 'Player13_y': nan, 'Player14_x': nan, 'Player14_y': nan, 'Ball_x': 0.45472, 'Ball_y': 0.38709}]`

Duplicate rows: 0

Duplicate frame IDs: 0

Period 1: frames 1–71268, time 0.04–2850.72, median interval 0.04 s (25 Hz), missing frame IDs 0, interval counts `{0.04: 71267}`

Period 2: frames 71269–145006, time 2850.76–5800.24, median interval 0.04 s (25 Hz), missing frame IDs 0, interval counts `{0.04: 73737}`

Global time range: 0.04–5800.24

Period starts: `[{'Period': 1, 'Frame': 1, 'Time [s]': 0.04}, {'Period': 2, 'Frame': 71269, 'Time [s]': 2850.76}]`

Nonpositive timestamp changes: 0

Player identifiers (14): ['Player11', 'Player1', 'Player2', 'Player3', 'Player4', 'Player5', 'Player6', 'Player7', 'Player8', 'Player9', 'Player10', 'Player12', 'Player13', 'Player14']

Player11: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 3791, ranges `{'Player11_x': {'min': -0.01736, 'max': 1.0324}, 'Player11_y': {'min': 0.11082, 'max': 0.82022}}`, first/last recorded frame 1–145006

Player1: complete 46706, incomplete 98300, only one coordinate 0, invalid numeric 0, outside [0,1] 2464, ranges `{'Player1_x': {'min': 0.00123, 'max': 1.00525}, 'Player1_y': {'min': 0.26461, 'max': 1.01723}}`, first/last recorded frame 1–46706

Player2: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 1004, ranges `{'Player2_x': {'min': 0.03201, 'max': 1.00118}, 'Player2_y': {'min': 0.07308, 'max': 1.00791}}`, first/last recorded frame 1–145006

Player3: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 341, ranges `{'Player3_x': {'min': -0.02359, 'max': 0.99494}, 'Player3_y': {'min': -0.05, 'max': 1.00402}}`, first/last recorded frame 1–145006

Player4: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 1753, ranges `{'Player4_x': {'min': 0.00499, 'max': 1.01391}, 'Player4_y': {'min': -0.02522, 'max': 1.03494}}`, first/last recorded frame 1–145006

Player5: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 874, ranges `{'Player5_x': {'min': -0.02973, 'max': 1.01758}, 'Player5_y': {'min': 0.01152, 'max': 1.01218}}`, first/last recorded frame 1–145006

Player6: complete 110849, incomplete 34157, only one coordinate 0, invalid numeric 0, outside [0,1] 1132, ranges `{'Player6_x': {'min': 0.00838, 'max': 1.02925}, 'Player6_y': {'min': -0.0074, 'max': 1.00388}}`, first/last recorded frame 1–110849

Player7: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 2747, ranges `{'Player7_x': {'min': -0.0064, 'max': 1.02996}, 'Player7_y': {'min': -0.00887, 'max': 1.03187}}`, first/last recorded frame 1–145006

Player8: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 1968, ranges `{'Player8_x': {'min': -0.00471, 'max': 1.04722}, 'Player8_y': {'min': -0.05, 'max': 1.00508}}`, first/last recorded frame 1–145006

Player9: complete 145006, incomplete 0, only one coordinate 0, invalid numeric 0, outside [0,1] 465, ranges `{'Player9_x': {'min': -0.00096, 'max': 1.03697}, 'Player9_y': {'min': 0.00894, 'max': 1.05}}`, first/last recorded frame 1–145006

Player10: complete 121392, incomplete 23614, only one coordinate 0, invalid numeric 0, outside [0,1] 2198, ranges `{'Player10_x': {'min': 0.00496, 'max': 1.01774}, 'Player10_y': {'min': -0.03468, 'max': 1.03012}}`, first/last recorded frame 1–121392

Player12: complete 98301, incomplete 46705, only one coordinate 0, invalid numeric 0, outside [0,1] 230, ranges `{'Player12_x': {'min': 0.00623, 'max': 0.98814}, 'Player12_y': {'min': 0.11589, 'max': 1.01143}}`, first/last recorded frame 46706–145006

Player13: complete 34158, incomplete 110848, only one coordinate 0, invalid numeric 0, outside [0,1] 13, ranges `{'Player13_x': {'min': 0.04657, 'max': 0.86377}, 'Player13_y': {'min': 0.04234, 'max': 1.00201}}`, first/last recorded frame 110849–145006

Player14: complete 23615, incomplete 121391, only one coordinate 0, invalid numeric 0, outside [0,1] 0, ranges `{'Player14_x': {'min': 0.16451, 'max': 0.90486}, 'Player14_y': {'min': 0.0118, 'max': 0.97591}}`, first/last recorded frame 121392–145006

Ball: complete 88251, incomplete 56755, only one coordinate 0, invalid numeric 0, outside [0,1] 2423, ranges `{'Ball_x': {'min': -0.04548, 'max': 1.05996}, 'Ball_y': {'min': -0.03991, 'max': 1.03782}}`, first/last recorded frame 1–143630

Player x range: -0.02973–1.04722

Player y range: -0.05–1.05

Complete player pairs per frame: `{11: 145003, 12: 3}`

Incomplete pairs can include inactive players or unobserved positions. Participation intervals require investigation.

Missing counts: `{'Period': 0, 'Frame': 0, 'Time [s]': 0, 'Player11_x': 0, 'Player11_y': 0, 'Player1_x': 98300, 'Player1_y': 98300, 'Player2_x': 0, 'Player2_y': 0, 'Player3_x': 0, 'Player3_y': 0, 'Player4_x': 0, 'Player4_y': 0, 'Player5_x': 0, 'Player5_y': 0, 'Player6_x': 34157, 'Player6_y': 34157, 'Player7_x': 0, 'Player7_y': 0, 'Player8_x': 0, 'Player8_y': 0, 'Player9_x': 0, 'Player9_y': 0, 'Player10_x': 23614, 'Player10_y': 23614, 'Player12_x': 46705, 'Player12_y': 46705, 'Player13_x': 110848, 'Player13_y': 110848, 'Player14_x': 121391, 'Player14_y': 121391, 'Ball_x': 56755, 'Ball_y': 56755}`

Missing percentages: `{'Period': 0.0, 'Frame': 0.0, 'Time [s]': 0.0, 'Player11_x': 0.0, 'Player11_y': 0.0, 'Player1_x': 67.79, 'Player1_y': 67.79, 'Player2_x': 0.0, 'Player2_y': 0.0, 'Player3_x': 0.0, 'Player3_y': 0.0, 'Player4_x': 0.0, 'Player4_y': 0.0, 'Player5_x': 0.0, 'Player5_y': 0.0, 'Player6_x': 23.556, 'Player6_y': 23.556, 'Player7_x': 0.0, 'Player7_y': 0.0, 'Player8_x': 0.0, 'Player8_y': 0.0, 'Player9_x': 0.0, 'Player9_y': 0.0, 'Player10_x': 16.285, 'Player10_y': 16.285, 'Player12_x': 32.209, 'Player12_y': 32.209, 'Player13_x': 76.444, 'Player13_y': 76.444, 'Player14_x': 83.714, 'Player14_y': 83.714, 'Ball_x': 39.14, 'Ball_y': 39.14}`

Empty columns: []



## Synchronization



Tracking frame/time keys identical: True

Ball coordinates identical across teams: True

Start: unmatched frames 0, absolute time difference max 0 s; zero frame references 0

End: unmatched frames 1, absolute time difference max 0 s; zero frame references 1
