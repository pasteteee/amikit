from mk import P, write
parts = [
 P("body", "body", label="bear body (under the costume)"), P("head", "head", "body", "sewn"),
 P("muzzle", "muzzle", "head", "sewn", label="cream muzzle"),
 P("nose", "face_feature", "muzzle", "sewn"),
 P("eye_l", "face_feature", "head", "embroidered", side="left", pair="eye_r", label="closed embroidered eye"),
 P("eye_r", "face_feature", "head", "embroidered", side="right", pair="eye_l", label="closed embroidered eye"),
 P("blush_l", "marking", "head", "colour_zone", side="left", pair="blush_r"),
 P("blush_r", "marking", "head", "colour_zone", side="right", pair="blush_l"),
 P("ear_l", "ear", "head", "sewn", side="left", pair="ear_r", label="round ear with cream inner"),
 P("ear_r", "ear", "head", "sewn", side="right", pair="ear_l", label="round ear with cream inner"),
 P("antenna_l", "accessory", "head", "sewn", 1, "left", "antenna_r", label="black bee antenna", placement="top of the head between the ears"),
 P("antenna_r", "accessory", "head", "sewn", 1, "right", "antenna_l", label="black bee antenna", placement="top of the head between the ears"),
 P("costume", "clothing", "body", "worn", 1, label="yellow-black striped bee sweater"),
 P("wing", "wing", "costume", "sewn", 2, label="pale blue bee wing", placement="on the back of the sweater"),
 P("sleeve_l", "clothing", "costume", "part_of", 1, "left", "sleeve_r"),
 P("sleeve_r", "clothing", "costume", "part_of", 1, "right", "sleeve_l"),
 P("paw_l", "arm", "body", "sewn", side="left", pair="paw_r"), P("paw_r", "arm", "body", "sewn", side="right", pair="paw_l"),
 P("leg_l", "leg", "body", "sewn", side="left", pair="leg_r", label="leg with cream foot pad"),
 P("leg_r", "leg", "body", "sewn", side="right", pair="leg_l", label="leg with cream foot pad"),
]
F = {
 "head": ([270, 240, 705, 560], [[490, 330], [600, 450]], [[360, 490], [400, 120]]),
 "muzzle": ([300, 440, 430, 540], [[385, 495]]), "nose": ([315, 470, 360, 505]),
 "eye_r": ([272, 415, 315, 447]), "eye_l": ([400, 430, 485, 462]), "blush_l": ([475, 465, 545, 520]),
 "ear_r": ([310, 145, 435, 285], [[340, 200], [345, 260]]), "ear_l": ([530, 145, 695, 305], [[610, 220]]),
 "antenna_r": ([355, 55, 450, 248], [[380, 100], [420, 200]]), "antenna_l": ([460, 55, 535, 250], [[510, 90], [490, 200]]),
 "costume": ([235, 525, 680, 790], [[480, 600], [480, 660]], [[300, 800], [440, 800]]),
 "wing": ([660, 485, 805, 655], [[730, 570]]),
 "sleeve_r": ([228, 610, 310, 760], [[265, 700]]), "sleeve_l": ([535, 640, 672, 790], [[590, 700]]),
 "paw_l": ([535, 775, 620, 855]),
 "leg_r": ([225, 690, 385, 860], [[300, 770], [340, 720]]), "leg_l": ([380, 715, 540, 890], [[440, 800]]),
}
Q = {
 "head": ([285, 240, 710, 560], [[500, 330], [620, 450]], [[360, 490], [420, 120]]),
 "muzzle": ([300, 440, 415, 540], [[365, 500]]), "nose": ([308, 470, 348, 505]),
 "eye_r": ([285, 418, 315, 447]), "eye_l": ([400, 430, 470, 462]), "blush_l": ([455, 465, 525, 520]),
 "ear_r": ([340, 145, 445, 265], [[365, 200]]), "ear_l": ([535, 145, 685, 305], [[620, 215]]),
 "antenna_r": ([368, 58, 460, 248], [[385, 90], [430, 200]]), "antenna_l": ([465, 55, 530, 250], [[512, 85], [490, 200]]),
 "costume": ([245, 535, 685, 790], [[480, 600], [470, 660]], [[310, 800], [440, 810]]),
 "wing": ([665, 490, 810, 655], [[740, 570]]),
 "sleeve_r": ([245, 615, 320, 760], [[280, 700]]), "sleeve_l": ([520, 640, 680, 790], [[565, 700]]),
 "paw_l": ([515, 780, 600, 855]),
 "leg_r": ([240, 690, 395, 870], [[300, 780], [350, 730]]), "leg_l": ([365, 715, 530, 895], [[440, 810]]),
}
S = {
 "head": ([298, 240, 735, 565], [[450, 350], [550, 450]], [[700, 490]]),
 "muzzle": ([668, 440, 737, 540], [[700, 495]]), "nose": ([713, 468, 737, 507]),
 "eye_r": ([635, 430, 690, 467]), "blush_r": ([600, 468, 660, 527]),
 "ear_r": ([395, 145, 510, 325], [[440, 240]]),
 "antenna_r": ([520, 55, 570, 250], [[545, 150]]),
 "costume": ([325, 540, 690, 860], [[450, 600], [420, 800]], [[600, 820]]),
 "wing": ([200, 490, 352, 690], [[270, 590]]),
 "sleeve_r": ([530, 675, 640, 800], [[580, 740]]), "paw_r": ([530, 780, 650, 862]),
 "leg_r": ([610, 690, 742, 877], [[690, 800]]),
}
B = {
 "head": ([280, 235, 705, 560], [[490, 400]]),
 "ear_l": ([263, 155, 415, 305], [[330, 230]]), "ear_r": ([560, 155, 712, 305], [[640, 230]]),
 "antenna_l": ([395, 55, 470, 240], [[430, 150]]), "antenna_r": ([500, 55, 585, 240], [[545, 150]]),
 "costume": ([290, 535, 700, 825], [[480, 650], [400, 780]]),
 "wing": ([640, 515, 790, 680], [[715, 595]]),
 "sleeve_l": ([240, 630, 320, 760], [[280, 700]]), "sleeve_r": ([668, 670, 745, 760], [[705, 720]]),
 "paw_l": ([235, 735, 292, 792]), "paw_r": ([700, 735, 752, 787]),
 "body": ([300, 800, 690, 872], [[500, 850]]),
}
cs = [1000, 1000]
write("bear-in-a-bee-costume", parts, {"front": F, "q34": Q, "side_r": S, "back": B}, coord_size={v: cs for v in ("front", "q34", "side_r", "back")})
