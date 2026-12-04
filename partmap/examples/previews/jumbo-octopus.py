from mk import P, write
T = ["front_l", "front_r", "side_l", "side_r", "back_l", "back_r", "raised_l"]
mirror = {"front_l": "front_r", "front_r": "front_l", "side_l": "side_r", "side_r": "side_l", "back_l": "back_r", "back_r": "back_l"}
parts = [
 P("body", "body", label="egg-shaped mantle (head and body in one)"),
 P("spot", "marking", "body", "colour_zone", label="pale blue spot on the crown"),
 P("eye_l", "face_feature", "body", "sewn", side="left", pair="eye_r"),
 P("eye_r", "face_feature", "body", "sewn", side="right", pair="eye_l"),
 P("blush_l", "marking", "body", "sewn", side="left", pair="blush_r", label="pink felt cheek circle"),
 P("blush_r", "marking", "body", "sewn", side="right", pair="blush_l", label="pink felt cheek circle"),
 P("mouth", "face_feature", "body", "embroidered"),
] + [P("tentacle_" + t, "leg", "body", "sewn", side="left" if t.endswith("_l") else "right",
       pair=("tentacle_" + mirror[t]) if t in mirror else None,
       label=f"curled tentacle ({t.replace('_', ' ')}); identity across views is a best guess") for t in T]
F = {
 "body": ([230, 125, 785, 760], [[500, 300], [500, 450]], [[300, 780], [700, 780]]),
 "spot": ([563, 143, 617, 192]),
 "eye_r": ([322, 482, 405, 565]), "eye_l": ([585, 482, 665, 565]),
 "blush_r": ([265, 535, 370, 665]), "blush_l": ([625, 525, 740, 665]), "mouth": ([440, 596, 540, 627]),
 "tentacle_front_r": ([215, 660, 490, 865], [[400, 780], [280, 720]]), "tentacle_front_l": ([525, 675, 750, 875], [[620, 800], [700, 730]]),
 "tentacle_side_r": ([90, 650, 250, 815], [[150, 740]]), "tentacle_back_r": ([170, 560, 270, 700], [[215, 610]]),
 "tentacle_side_l": ([740, 640, 905, 820], [[840, 740]]), "tentacle_raised_l": ([780, 400, 900, 640], [[850, 460], [800, 600]]),
}
Q = {
 "body": ([250, 128, 790, 700], [[520, 300], [520, 450]], [[300, 760], [560, 790]]),
 "spot": ([565, 145, 632, 195]),
 "eye_r": ([288, 470, 352, 545]), "eye_l": ([515, 480, 598, 560]),
 "blush_r": ([255, 510, 335, 640]), "blush_l": ([560, 528, 695, 660]), "mouth": ([388, 583, 480, 617]),
 "tentacle_front_r": ([165, 640, 450, 840], [[350, 760], [220, 700]]), "tentacle_front_l": ([475, 675, 660, 870], [[560, 800], [620, 710]]),
 "tentacle_side_r": ([95, 620, 255, 780], [[140, 700]]), "tentacle_back_r": ([230, 560, 300, 650], [[260, 600]]),
 "tentacle_side_l": ([720, 640, 865, 830], [[790, 760]]), "tentacle_raised_l": ([785, 400, 925, 620], [[860, 460], [800, 580]]),
}
S = {
 "body": ([240, 130, 780, 740], [[520, 300], [650, 500]], [[400, 780], [700, 780]]),
 "spot": ([468, 148, 552, 200]),
 "eye_l": ([275, 465, 335, 540]), "blush_l": ([315, 525, 435, 645]),
 "tentacle_front_r": ([130, 600, 245, 740], [[180, 650]]), "tentacle_front_l": ([155, 640, 385, 850], [[260, 780], [330, 690]]),
 "tentacle_side_l": ([375, 670, 530, 880], [[450, 800]]), "tentacle_back_l": ([570, 665, 830, 860], [[700, 800], [620, 710]]),
 "tentacle_raised_l": ([740, 590, 895, 780], [[840, 700]]),
}
B = {
 "body": ([235, 125, 785, 750], [[500, 300], [500, 500]], [[350, 780], [650, 780]]),
 "tentacle_back_l": ([235, 685, 480, 870], [[330, 800], [420, 720]]), "tentacle_back_r": ([525, 680, 760, 880], [[650, 820], [580, 720]]),
 "tentacle_side_l": ([100, 640, 260, 810], [[160, 740]]), "tentacle_side_r": ([745, 640, 910, 815], [[850, 740]]),
 "tentacle_front_l": ([170, 568, 262, 665], [[215, 610]]), "tentacle_front_r": ([752, 575, 842, 665], [[795, 615]]),
}
cs = [1000, 1000]
write("jumbo-octopus", parts, {"front": F, "q34": Q, "side_l": S, "back": B}, coord_size={v: cs for v in ("front", "q34", "side_l", "back")})
