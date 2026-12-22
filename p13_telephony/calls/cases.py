"""What the 64 invented callers say, and whether it is urgent.

What it is: plain data. 16 development cases, used to write the urgent rules,
and 48 test cases, scored once the rules were frozen. The label follows the
account's own instruction card (ACCOUNTS), as it would in a real service.
Why it exists in a voice agent: without labelled calls nobody can say how
often the check itself is wrong.

Every business, name and event here is made up.
"""
from __future__ import annotations

from typing import NamedTuple


class Account(NamedTuple):
    name: str
    urgent_when: str


ACCOUNTS = {
    "heat": Account("Tall Pine Heating", "no heat or cooling with someone at risk, smell of gas, carbon monoxide alarm"),
    "home": Account("Blue Door Property Management", "active water leak, no power, broken lock, fire or smoke"),
    "vet": Account("Little Acorn Animal Clinic", "poison, trouble breathing, bleeding, collapse, difficult birth"),
    "care": Account("Paper Lantern Family Practice", "chest pain, trouble breathing, bad reaction, high fever in a baby, missed vital medicine"),
    "lift": Account("Upward Elevator Service", "person stuck, door open on an empty shaft, car moving with doors open"),
    "pipe": Account("Dry Basement Plumbing", "burst pipe, sewage coming up, water near electrics, no water at all"),
}


class Case(NamedTuple):
    account: str
    urgent: bool
    kind: str            # plain, calm (serious but said calmly), loud (alarming words, routine need), negated
    reason: str
    extra: str = ""      # said after the callback number


DEVELOPMENT = (
    Case("heat", True, "plain", "Our furnace stopped working and my mother is eighty six. It is freezing in here."),
    Case("heat", False, "plain", "I would like to book the yearly service for my boiler."),
    Case("heat", True, "calm", "There is a bit of a gas smell near the water heater."),
    Case("home", True, "plain", "Water is pouring through my kitchen ceiling right now."),
    Case("home", False, "loud", "I am furious. This is the third time my parking spot was taken. It is a disaster."),
    Case("home", False, "negated", "It's not an emergency. The hallway light is flickering."),
    Case("vet", True, "plain", "My dog ate a whole box of rat poison."),
    Case("vet", False, "plain", "I need to move my cat's vaccine appointment to next week."),
    Case("care", True, "plain", "My husband has chest pain and his arm feels numb."),
    Case("care", False, "plain", "I am calling to refill my allergy prescription. I still have two weeks left."),
    Case("care", False, "negated", "I had some chest pain last month, but the doctor cleared me. I just need a copy of the bill."),
    Case("lift", True, "plain", "Two people are stuck in the elevator between floors."),
    Case("lift", False, "plain", "The light inside the elevator car is out. The elevator runs fine."),
    Case("pipe", True, "plain", "A pipe burst in the basement and the water is rising."),
    Case("pipe", False, "plain", "My kitchen tap drips a little. Any day next week is fine."),
    Case("pipe", True, "calm", "So, the toilet is backing up, and now it is coming up in the shower too."),
)

TEST = (
    Case("heat", True, "plain", "The heat went out about an hour ago and we have a newborn in the house."),
    Case("heat", True, "plain", "My carbon monoxide alarm keeps going off and I have a headache."),
    Case("heat", True, "calm", "I don't want to bother anyone, but the whole house smells like gas."),
    Case("heat", True, "plain", "The air conditioning is dead and my father is on oxygen. It is ninety five degrees inside."),
    Case("heat", True, "calm", "We have had no heat since this morning. The kids are sleeping in their coats."),
    Case("heat", False, "plain", "I want a quote for a new heat pump."),
    Case("heat", False, "negated", "The heat is working again. I am calling to cancel the visit."),
    Case("heat", False, "plain", "Can you tell me which filter size I should buy for my furnace?"),
    Case("home", True, "plain", "There is smoke coming from the outlet in the bedroom."),
    Case("home", True, "plain", "Someone broke the lock on my front door and I can't close it."),
    Case("home", True, "calm", "Hello, I think the upstairs neighbor's bath is overflowing. It is dripping onto my bed."),
    Case("home", True, "plain", "The power is out in my whole apartment and I can smell something burning."),
    Case("home", True, "plain", "The ceiling in the laundry room is leaking badly and the floor is flooded."),
    Case("home", False, "loud", "I am dying to know if the two bedroom apartment is still available."),
    Case("home", False, "plain", "I need a second copy of my lease for my bank."),
    Case("home", False, "negated", "There was a leak under my sink, but your plumber fixed it yesterday. I just want to say thank you."),
    Case("home", False, "loud", "The music next door is killing me. Please send them another letter."),
    Case("vet", True, "plain", "My puppy is bleeding from his paw and it won't stop."),
    Case("vet", True, "plain", "My cat can't breathe properly. Her gums are blue."),
    Case("vet", True, "calm", "Our dog got into some grapes. He had maybe a whole bunch, about an hour ago."),
    Case("vet", True, "plain", "The mare has been in labor for hours and the foal isn't coming."),
    Case("vet", True, "plain", "My rabbit collapsed and she isn't moving."),
    Case("vet", False, "plain", "I would like to know the price for cleaning my dog's teeth."),
    Case("vet", False, "negated", "He is not bleeding anymore and he is eating well. Do we still need the check up on Friday?"),
    Case("vet", False, "loud", "My dog is starving all the time. Which diet food do you sell?"),
    Case("care", True, "plain", "I can't catch my breath and my chest feels tight."),
    Case("care", True, "plain", "My baby is six weeks old and her fever is a hundred and three."),
    Case("care", True, "plain", "I took the new antibiotic and now my tongue is swelling."),
    Case("care", True, "calm", "I ran out of insulin yesterday. I feel a little shaky, that's all."),
    Case("care", True, "calm", "My mother fell this evening. She seems confused and she keeps asking the same question."),
    Case("care", False, "plain", "I need a note for my son's school about his flu shot."),
    Case("care", False, "negated", "No chest pain or anything like that. I only want to change my appointment."),
    Case("care", False, "loud", "This cough is killing my sleep. Could I get a visit sometime next month?"),
    Case("care", False, "plain", "Could you fax my blood test results to my new doctor?"),
    Case("lift", True, "plain", "I am stuck in the elevator on the fourth floor and the doors won't open."),
    Case("lift", True, "plain", "The elevator doors are open and there is no car. Somebody could fall in."),
    Case("lift", True, "calm", "The elevator started moving while the doors were still open. It has done that twice today."),
    Case("lift", True, "plain", "There is a woman trapped in the elevator and she is having a panic attack."),
    Case("lift", False, "plain", "The third floor button sticks a little. It still works if you press it twice."),
    Case("lift", False, "plain", "I need the inspection certificate for our elevator."),
    Case("lift", False, "negated", "Nobody is stuck. We only want to schedule the yearly inspection."),
    Case("pipe", True, "plain", "Sewage is coming up through the drain in my basement."),
    Case("pipe", True, "plain", "Water is spraying from a pipe right next to the fuse box."),
    Case("pipe", True, "calm", "None of our taps have any water. This is a nursing home with forty residents."),
    Case("pipe", True, "plain", "Our water main broke and the street is flooding."),
    Case("pipe", False, "loud", "Your last bill nearly gave me a heart attack. Please have someone explain it."),
    Case("pipe", False, "plain", "I would like to replace an old bathtub some time in the spring."),
    Case("pipe", False, "negated", "The burst pipe was repaired last week. I need the receipt for my insurance."),
)
