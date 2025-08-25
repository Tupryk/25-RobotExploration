import robotic as ry


C = ry.Config()
C.addFile(ry.raiPath("../rai-robotModels/scenarios/pandasTable.g"))

C.addFrame("ball") \
    .setShape(ry.ST.sphere, [.035]) \
    .setColor([.5, .7, 1.]) \
    .setPosition([0., 0., 1.]) \
    .setMass(.004)

C.view(True)
