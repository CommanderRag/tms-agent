# Kick-off call transcript (auto-generated, lightly edited)

**Ritu (Ops head):** Okay so thanks for joining. Basically NDRs are killing us. Karan can explain the TMS side.

**Karan (TMS engineer):** Yeah so the TMS has an NDR feed, you poll it, it's paginated, fifty per page. There's a webhook too but honestly it drops events sometimes, so poll anyway. Rate limit is thirty a minute per key, don't ask me why, it's legacy.

**Ritu:** And it goes down. Like, a lot.

**Karan:** It returns 500s sometimes, yes. Retry. But careful with the write calls. Last quarter a vendor retried a reschedule and the courier got the same shipment twice in his run. If you send an Idempotency-Key header we dedupe on our side. If you don't, we don't.

**Fatima (NDR desk lead):** Can I say something about the customers? Half of them in the north reply in Hinglish, Roman script. Tamil Nadu customers mostly reply in Tamil. Older customers in UP and Bihar write in Hindi script. And people get angry. Some are abusive. My team is told to just end politely.

**Ritu:** Also some say "I never ordered this." Sometimes it's true, sometimes the brother ordered it. If they insist, we mark RTO. Don't fight.

**Fatima:** And if the address is wrong, we need the house number, a landmark and the pincode. The pincode is wrong very often. The TMS rejects pincodes we don't serve.

**Karan:** There's a pincode endpoint. Use it before writing the address.

**Ritu:** COD not ready: we can switch them to prepaid. The TMS sends the payment link. Do not, I repeat, do not offer discounts. Last year someone on the desk offered 10% off to save an RTO and the brand billed us.

**Fatima:** What happens if they just don't reply?

**Ritu:** One reminder. Then it comes to my team. We don't spam.

**Karan:** And STOP. Legal is very clear. If someone says STOP, we call the opt-out endpoint and we never message them again.

**Ritu:** What I want to see on Friday: my team opens a screen, sees every conversation, can jump in, and I see how many we rescued. And honestly I want to know what it costs per rescued shipment. If it's more than ten rupees I need a story for finance.

**Fatima:** One more thing, please don't send customer numbers to ChatGPT or whatever. Legal again.

**Ritu:** Right. Questions? No? Okay, sandbox keys are on the TMS docs page. Bye.
