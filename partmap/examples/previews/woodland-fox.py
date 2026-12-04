from mk import P, write
parts = [
 P("body", "body"), P("head", "head", "body", "sewn"),
 P("face_mask", "marking", "head", "colour_zone", label="white face mask and cheeks"),
 P("blush_l", "marking", "head", "colour_zone", side="left", label="pink cheek circle"),
 P("ear_l", "ear", "head", "sewn", side="left", pair="ear_r", label="tall ear with brown tip"),
 P("ear_r", "ear", "head", "sewn", side="right", pair="ear_l", label="tall ear with brown tip"),
 P("eye_l", "face_feature", "head", "sewn", side="left", pair="eye_r"),
 P("eye_r", "face_feature", "head", "sewn", side="right", pair="eye_l"),
 P("nose", "face_feature", "head", "sewn"), P("mouth", "face_feature", "head", "embroidered"),
 P("belly", "marking", "body", "colour_zone", label="white chest"),
 P("arm_l", "arm", "body", "sewn", side="left", pair="arm_r", label="arm with brown paw"),
 P("arm_r", "arm", "body", "sewn", side="right", pair="arm_l", label="arm with brown paw"),
 P("leg_l", "leg", "body", "sewn", side="left", pair="leg_r"), P("leg_r", "leg", "body", "sewn", side="right", pair="leg_l"),
 P("tail", "tail", "body", "sewn", label="tail with white tip, curling up at the toy's right side"),
 P("mushroom", "accessory", "arm_l", "held", 1, label="red fly-agaric mushroom with white stem and spots",
   placement="held in front of the belly by the paws"),
]
F = {
 "head": ([285, 245, 755, 565], [[450, 330], [700, 420]], [[420, 500]]),
 "face_mask": ([290, 400, 715, 590], [[400, 520], [620, 520], [410, 578]], [[450, 330], [380, 650]]),
 "ear_r": ([282, 85, 475, 335], [[330, 150], [350, 240]]), "ear_l": ([495, 85, 705, 370], [[650, 160], [590, 250]]),
 "eye_r": ([280, 405, 345, 480]), "eye_l": ([478, 425, 555, 500]), "nose": ([350, 505, 400, 545]),
 "mouth": ([385, 568, 445, 590]), "blush_l": ([560, 475, 650, 550]),
 "body": ([325, 540, 735, 875], [[650, 650], [600, 820]], [[480, 690]]),
 "belly": ([340, 595, 580, 830], [[380, 650], [380, 760]], [[410, 540], [420, 580]]),
 "mushroom": ([415, 615, 645, 835], [[500, 690], [530, 790]]),
 "tail": ([208, 545, 350, 690], [[250, 620], [320, 580]]),
 "arm_r": ([287, 685, 365, 750]), "arm_l": ([470, 742, 545, 785]),
 "leg_r": ([335, 795, 450, 875]), "leg_l": ([460, 825, 610, 905]),
}
Q = {
 "head": ([290, 250, 760, 560], [[600, 350], [720, 430]], [[400, 520]]),
 "face_mask": ([285, 400, 700, 565], [[380, 520], [650, 525]], [[600, 350]]),
 "ear_r": ([320, 85, 490, 330], [[370, 200]]), "ear_l": ([490, 90, 665, 380], [[620, 200]]),
 "eye_r": ([280, 395, 328, 465]), "eye_l": ([430, 418, 498, 490]), "nose": ([313, 490, 355, 528]),
 "mouth": ([345, 553, 410, 574]), "blush_l": ([505, 470, 600, 545]),
 "body": ([300, 540, 725, 860], [[650, 650], [600, 800]], [[470, 680]]),
 "belly": ([335, 590, 560, 820], [[365, 620], [370, 760]], [[380, 540], [380, 570]]),
 "mushroom": ([370, 600, 590, 820], [[470, 670], [480, 780]]),
 "tail": ([228, 545, 345, 690], [[265, 610]]),
 "arm_r": ([275, 670, 350, 725]), "arm_l": ([415, 725, 480, 765]),
 "leg_r": ([320, 770, 425, 860]), "leg_l": ([425, 810, 545, 895]),
}
S = {
 "head": ([285, 240, 750, 565], [[600, 350], [650, 450]], [[350, 510]]),
 "face_mask": ([285, 440, 610, 565], [[330, 510], [560, 520]], [[600, 350]]),
 "ear_l": ([490, 85, 590, 370], [[540, 200], [540, 300]]), "ear_r": ([400, 85, 490, 280], [[440, 170]]),
 "eye_l": ([340, 410, 400, 480]), "eye_r": ([295, 385, 322, 445]), "nose": ([258, 473, 292, 512]),
 "blush_l": ([400, 465, 495, 545]),
 "body": ([330, 540, 725, 850], [[600, 650], [620, 800]], [[380, 680]]),
 "mushroom": ([288, 592, 485, 812], [[380, 660], [400, 780]]),
 "leg_l": ([355, 800, 500, 885], [[420, 850]]), "leg_r": ([318, 758, 357, 832]),
}
B = {
 "head": ([290, 240, 700, 540], [[500, 400], [450, 300]]),
 "ear_l": ([275, 85, 465, 330], [[350, 200]]), "ear_r": ([535, 85, 720, 330], [[650, 200]]),
 "body": ([320, 520, 690, 830], [[500, 650], [450, 780]]),
 "tail": ([650, 395, 805, 605], [[760, 440], [680, 550]]),
 "arm_l": ([250, 540, 355, 700], [[300, 630]]),
 "mushroom": ([192, 520, 330, 725], [[230, 580]]),
 "leg_l": ([345, 780, 480, 870]), "leg_r": ([515, 790, 655, 875]),
}
cs = [1000, 1000]
write("woodland-fox", parts, {"front": F, "q34": Q, "side_l": S, "back": B}, coord_size={v: cs for v in ("front", "q34", "side_l", "back")})
