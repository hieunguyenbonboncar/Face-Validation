"""In-process passenger/vehicle/trip demo used by the CMS flow UI.

The production Fleet API owns these resources. This module mirrors the payload
shape and state transitions locally so the frontend can demonstrate the complete
passenger flow without staging credentials.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import uuid4

_LOCAL_TZ = timezone(timedelta(hours=7))


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _local_date(value: str) -> str:
    return datetime.fromisoformat(value).astimezone(_LOCAL_TZ).date().isoformat()


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:8]}"


@dataclass
class Contact:
    contact_id: str
    passenger_id: str
    full_name: str
    phone: str
    relationship: str = "guardian"
    enable_notification: bool = True
    enable_messaging: bool = True
    status: str = "active"

    def to_dict(self) -> dict:
        return {
            "contactId": self.contact_id,
            "passengerId": self.passenger_id,
            "fullName": self.full_name,
            "phone": self.phone,
            "relationship": self.relationship,
            "enableNotification": self.enable_notification,
            "enableMessaging": self.enable_messaging,
            "status": self.status,
        }


@dataclass
class Passenger:
    passenger_id: str
    business_id: str
    external_code: str
    full_name: str
    phone: str = ""
    notes: str = ""
    status: str = "active"
    vehicle_id: str | None = None
    created_at: str = ""
    updated_at: str = ""

    def to_dict(
        self,
        *,
        vehicle: dict | None = None,
        contacts: list[Contact] | None = None,
        enrolled: bool = False,
        media: list[dict] | None = None,
    ) -> dict:
        return {
            "passengerId": self.passenger_id,
            "id": self.passenger_id,
            "businessId": self.business_id,
            "externalCode": self.external_code,
            "fullName": self.full_name,
            "phone": self.phone,
            "notes": self.notes,
            "status": self.status,
            "vehicleId": self.vehicle_id,
            "vehicle": vehicle,
            "contacts": [c.to_dict() for c in contacts or []],
            "media": list(media or []),
            "faceEnrolled": enrolled,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
        }


@dataclass
class PassengerEvent:
    event_id: str
    passenger_id: str
    event_type: str
    vehicle_id: str
    device_id: str
    trip_id: str | None
    occurred_at: str
    lat: float | None = None
    lng: float | None = None
    raw_payload: dict | None = None

    def to_dict(
        self,
        *,
        passenger: Passenger | None = None,
        vehicle: dict | None = None,
        device: dict | None = None,
        trip: dict | None = None,
    ) -> dict:
        return {
            "eventId": self.event_id,
            "id": self.event_id,
            "passengerId": self.passenger_id,
            "passenger": passenger.to_dict(vehicle=vehicle) if passenger else None,
            "eventType": self.event_type,
            "vehicleId": self.vehicle_id,
            "vehicle": vehicle,
            "deviceId": self.device_id,
            "device": device,
            "tripId": self.trip_id,
            "trip": trip,
            "occurredAt": self.occurred_at,
            "lat": self.lat,
            "lng": self.lng,
            "rawPayload": self.raw_payload or {},
        }


@dataclass
class PassengerAlarm:
    alarm_id: str
    passenger_id: str
    trip_id: str
    vehicle_id: str
    alarm_type: str
    message: str
    notification_sent: bool = False
    sms_sent: bool = False
    zalo_sent: bool = False
    notified_at: str = ""
    created_at: str = ""

    def to_dict(self) -> dict:
        return {
            "alarmId": self.alarm_id,
            "id": self.alarm_id,
            "passengerId": self.passenger_id,
            "tripId": self.trip_id,
            "vehicleId": self.vehicle_id,
            "alarmType": self.alarm_type,
            "message": self.message,
            "notificationSent": self.notification_sent,
            "smsSent": self.sms_sent,
            "zaloSent": self.zalo_sent,
            "notifiedAt": self.notified_at,
            "createdAt": self.created_at,
        }


class PassengerFlowDemoStore:
    def __init__(self, *, seed_demo_data: bool = True) -> None:
        self._lock = threading.RLock()
        self._seed_demo_data = seed_demo_data
        self.reset()

    def reset(self) -> dict:
        with self._lock:
            morning = datetime.now(timezone.utc).replace(hour=0, minute=30, second=0, microsecond=0)
            afternoon = morning + timedelta(hours=7, minutes=45)
            self.business = {
                "businessId": "biz_sao_mai",
                "name": "Truong Tieu hoc Sao Mai",
            }
            self.vehicles = {
                "veh_51f": {
                    "vehicleId": "veh_51f",
                    "plateNumber": "51F-234.56",
                    "internalCode": "Bus A",
                    "status": "running",
                },
                "veh_62b": {
                    "vehicleId": "veh_62b",
                    "plateNumber": "62B-111.22",
                    "internalCode": "Bus B",
                    "status": "stopped",
                },
            }
            self.devices = {
                "dashcam-51f": {
                    "deviceId": "dev_51f",
                    "deviceName": "dashcam-51f",
                    "vehicleId": "veh_51f",
                }
            }
            self.trips = {
                "trip_morning": {
                    "tripId": "trip_morning",
                    "businessId": "biz_sao_mai",
                    "vehicleId": "veh_51f",
                    "driverName": "Tai xe Xuan",
                    "startedAt": morning.isoformat(),
                    "endedAt": "",
                    "status": "active",
                    "name": "Chuyen sang",
                },
                "trip_yesterday": {
                    "tripId": "trip_yesterday",
                    "businessId": "biz_sao_mai",
                    "vehicleId": "veh_51f",
                    "driverName": "Tai xe Xuan",
                    "startedAt": (morning - timedelta(days=1)).isoformat(),
                    "endedAt": (morning - timedelta(days=1, hours=-1)).isoformat(),
                    "status": "completed",
                    "name": "Chuyen sang hom qua",
                },
                "trip_afternoon": {
                    "tripId": "trip_afternoon",
                    "businessId": "biz_sao_mai",
                    "vehicleId": "veh_51f",
                    "driverName": "Tai xe Xuan",
                    "startedAt": afternoon.isoformat(),
                    "endedAt": "",
                    "status": "planned",
                    "name": "Chuyen chieu",
                },
            }
            self.passengers: dict[str, Passenger] = {}
            self.contacts: dict[str, list[Contact]] = {}
            self.events: list[PassengerEvent] = []
            self.alarms: dict[str, PassengerAlarm] = {}
            self.notifications: list[dict] = []
            if self._seed_demo_data:
                self._seed_passenger(
                    "psg_an",
                    "PSG-1001",
                    "Nguyen Minh An",
                    "0901111001",
                    "Me An",
                    True,
                    True,
                )
                self._seed_passenger(
                    "psg_binh",
                    "PSG-1002",
                    "Tran Gia Binh",
                    "0901111002",
                    "Ba Binh",
                    True,
                    True,
                )
                self._seed_passenger(
                    "psg_chi",
                    "PSG-1003",
                    "Le Mai Chi",
                    "0901111003",
                    "Me Chi",
                    False,
                    True,
                )
                self._seed_event(
                    "psg_an", "check_in", "trip_morning", morning + timedelta(minutes=15)
                )
                self._seed_event(
                    "psg_binh",
                    "check_in",
                    "trip_morning",
                    morning + timedelta(minutes=18),
                )
                self._seed_event(
                    "psg_an",
                    "check_out",
                    "trip_morning",
                    morning + timedelta(minutes=48),
                )
            return self.snapshot()

    def _seed_passenger(
        self,
        passenger_id: str,
        code: str,
        name: str,
        phone: str,
        contact_name: str,
        notify: bool,
        messaging: bool,
    ) -> None:
        stamp = _now()
        self.passengers[passenger_id] = Passenger(
            passenger_id=passenger_id,
            business_id=self.business["businessId"],
            external_code=code,
            full_name=name,
            phone=phone,
            vehicle_id="veh_51f",
            created_at=stamp,
            updated_at=stamp,
        )
        self.contacts[passenger_id] = [
            Contact(
                contact_id=f"ct_{passenger_id}",
                passenger_id=passenger_id,
                full_name=contact_name,
                phone=phone,
                enable_notification=notify,
                enable_messaging=messaging,
            )
        ]

    def _seed_event(
        self, passenger_id: str, event_type: str, trip_id: str, occurred_at: datetime
    ) -> None:
        trip = self.trips[trip_id]
        self.events.append(
            PassengerEvent(
                event_id=_id("evt"),
                passenger_id=passenger_id,
                event_type=event_type,
                vehicle_id=trip["vehicleId"],
                device_id="dev_51f",
                trip_id=trip_id,
                occurred_at=occurred_at.isoformat(),
                lat=10.77,
                lng=106.7,
            )
        )

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "business": self.business,
                "vehicles": list(self.vehicles.values()),
                "devices": list(self.devices.values()),
                "trips": [self._trip_dict(t) for t in self.trips.values()],
                "notifications": list(self.notifications),
            }

    def list_passengers(
        self,
        *,
        business_id: str | None = None,
        vehicle_id: str | None = None,
        trip_id: str | None = None,
        enrolled_ids: set[str] | None = None,
    ) -> dict:
        with self._lock:
            passengers = list(self.passengers.values())
            if business_id:
                passengers = [p for p in passengers if p.business_id == business_id]
            if vehicle_id:
                passengers = [p for p in passengers if p.vehicle_id == vehicle_id]
            if trip_id:
                ids = {e.passenger_id for e in self.events if e.trip_id == trip_id}
                passengers = [p for p in passengers if p.passenger_id in ids]
            rows = [self._passenger_dict(p, enrolled_ids=enrolled_ids) for p in passengers]
            return {"passengers": rows, "total": len(rows)}

    def create_passenger(self, payload: dict) -> dict:
        name = str(payload.get("full_name") or payload.get("fullName") or "").strip()
        if not name:
            raise ValueError("full_name must not be blank")
        business_id = str(
            payload.get("business_id")
            or payload.get("businessId")
            or self.business["businessId"]
        )
        passenger_id = _id("psg")
        stamp = _now()
        passenger = Passenger(
            passenger_id=passenger_id,
            business_id=business_id,
            external_code=f"PSG-{uuid4().hex[:6].upper()}",
            full_name=name,
            phone=str(payload.get("phone") or "").strip(),
            notes=str(payload.get("notes") or "").strip(),
            vehicle_id=payload.get("vehicle_id") or payload.get("vehicleId"),
            created_at=stamp,
            updated_at=stamp,
        )
        with self._lock:
            self.passengers[passenger_id] = passenger
            self.contacts[passenger_id] = []
            for raw in payload.get("contacts") or []:
                self.add_contact(passenger_id, raw)
            return self._passenger_dict(passenger)

    def update_passenger(self, passenger_id: str, payload: dict) -> dict | None:
        with self._lock:
            passenger = self.passengers.get(passenger_id)
            if passenger is None:
                return None
            if "full_name" in payload or "fullName" in payload:
                name = str(payload.get("full_name") or payload.get("fullName") or "").strip()
                if not name:
                    raise ValueError("full_name must not be blank")
                passenger.full_name = name
            if "phone" in payload:
                passenger.phone = str(payload.get("phone") or "").strip()
            if "notes" in payload:
                passenger.notes = str(payload.get("notes") or "").strip()
            if "status" in payload:
                status = str(payload.get("status") or "").strip()
                if status not in {"active", "inactive"}:
                    raise ValueError("status must be active or inactive")
                passenger.status = status
            passenger.updated_at = _now()
            for raw in payload.get("contacts") or []:
                self.upsert_primary_contact(passenger_id, raw)
            return self._passenger_dict(passenger)

    def get_passenger(self, passenger_id: str) -> dict | None:
        with self._lock:
            passenger = self.passengers.get(passenger_id)
            return self._passenger_dict(passenger) if passenger else None

    def assign_vehicle(self, passenger_id: str, vehicle_id: str | None) -> dict | None:
        with self._lock:
            passenger = self.passengers.get(passenger_id)
            if passenger is None:
                return None
            passenger.vehicle_id = vehicle_id
            passenger.updated_at = _now()
            return self._passenger_dict(passenger)

    def add_contact(self, passenger_id: str, raw: dict) -> dict:
        contact = Contact(
            contact_id=_id("ct"),
            passenger_id=passenger_id,
            full_name=str(raw.get("full_name") or raw.get("fullName") or "Nguoi lien he"),
            phone=str(raw.get("phone") or ""),
            relationship=str(raw.get("relationship") or "guardian"),
            enable_notification=bool(
                raw.get("enable_notification", raw.get("enableNotification", True))
            ),
            enable_messaging=bool(raw.get("enable_messaging", raw.get("enableMessaging", True))),
        )
        self.contacts.setdefault(passenger_id, []).append(contact)
        return contact.to_dict()

    def upsert_primary_contact(self, passenger_id: str, raw: dict) -> dict:
        with self._lock:
            existing = self.contacts.setdefault(passenger_id, [])
            if existing:
                contact = existing[0]
                contact.full_name = str(
                    raw.get("full_name") or raw.get("fullName") or contact.full_name
                ).strip()
                contact.phone = str(raw.get("phone") or contact.phone).strip()
                contact.relationship = str(raw.get("relationship") or contact.relationship)
                contact.enable_notification = bool(
                    raw.get(
                        "enable_notification",
                        raw.get("enableNotification", contact.enable_notification),
                    )
                )
                contact.enable_messaging = bool(
                    raw.get(
                        "enable_messaging",
                        raw.get("enableMessaging", contact.enable_messaging),
                    )
                )
                return contact.to_dict()
            return self.add_contact(passenger_id, raw)

    def contacts_for(self, passenger_id: str) -> list[dict] | None:
        with self._lock:
            if passenger_id not in self.passengers:
                return None
            return [c.to_dict() for c in self.contacts.get(passenger_id, [])]

    def events_for(self, passenger_id: str) -> list[dict] | None:
        with self._lock:
            if passenger_id not in self.passengers:
                return None
            return [self._event_dict(e) for e in self.events if e.passenger_id == passenger_id]

    def alarms_for(self, passenger_id: str) -> list[dict] | None:
        with self._lock:
            if passenger_id not in self.passengers:
                return None
            alarms = [a.to_dict() for a in self.alarms.values() if a.passenger_id == passenger_id]
            return sorted(alarms, key=lambda a: a["createdAt"], reverse=True)

    def list_trips(self, *, business_id: str | None = None, status: str | None = None) -> dict:
        with self._lock:
            trips = list(self.trips.values())
            if business_id:
                trips = [t for t in trips if t["businessId"] == business_id]
            if status:
                trips = [t for t in trips if t["status"] == status]
            rows = [self._trip_dict(t) for t in trips]
            return {"trips": rows, "total": len(rows)}

    def get_trip(self, trip_id: str) -> dict | None:
        with self._lock:
            trip = self.trips.get(trip_id)
            return self._trip_dict(trip) if trip else None

    def start_trip(self, payload: dict) -> dict:
        with self._lock:
            vehicle_id = str(payload.get("vehicle_id") or payload.get("vehicleId") or "").strip()
            if not vehicle_id:
                vehicle_id = "veh_51f"
            if vehicle_id not in self.vehicles:
                raise KeyError("vehicle")

            active = self._active_trip_for_vehicle(vehicle_id)
            if active is not None:
                return {"trip": self._trip_dict(active), "alreadyActive": True}

            business_id = str(
                payload.get("business_id")
                or payload.get("businessId")
                or self.business["businessId"]
            )
            trip_id = _id("trip")
            driver_name = str(
                payload.get("driver_name") or payload.get("driverName") or "Tai xe demo"
            ).strip()
            name = str(payload.get("name") or "Chuyen moi").strip()
            self.trips[trip_id] = {
                "tripId": trip_id,
                "businessId": business_id,
                "vehicleId": vehicle_id,
                "driverName": driver_name,
                "startedAt": _now(),
                "endedAt": "",
                "status": "active",
                "name": name,
            }
            self.vehicles[vehicle_id]["status"] = "running"
            return {"trip": self._trip_dict(self.trips[trip_id]), "alreadyActive": False}

    def device_check_in(self, device_name: str, payload: dict) -> dict:
        return self._device_event(device_name, payload, requested_type="check_in")

    def device_check_out(self, device_name: str, payload: dict) -> dict:
        return self._device_event(device_name, payload, requested_type="check_out")

    def _device_event(self, device_name: str, payload: dict, *, requested_type: str) -> dict:
        with self._lock:
            device = self.devices.get(device_name)
            if device is None:
                raise KeyError("device")
            vehicle_id = device["vehicleId"]
            active_trip = self._active_trip_for_vehicle(vehicle_id)
            passenger_id = str(
                payload.get("passenger_id") or payload.get("passengerId") or ""
            ).strip()
            auto_created = False
            if not passenger_id:
                if requested_type == "check_out":
                    raise ValueError("passenger_id is required for check-out")
                created = self.create_passenger(
                    {
                        "business_id": self.business["businessId"],
                        "vehicle_id": vehicle_id,
                        "full_name": (
                            payload.get("full_name") or payload.get("fullName") or "Khach moi"
                        ),
                        "phone": payload.get("phone") or "",
                    }
                )
                passenger_id = created["passengerId"]
                auto_created = True
            passenger = self.passengers.get(passenger_id)
            if passenger is None:
                raise KeyError("passenger")
            if passenger.vehicle_id != vehicle_id:
                passenger.vehicle_id = vehicle_id
                passenger.updated_at = _now()

            active_trip_id = active_trip["tripId"] if active_trip else None
            trip_id = active_trip_id
            event_type = requested_type
            disable_toggle = bool(payload.get("disable_toggle") or payload.get("disableToggle"))
            open_check_in = self._open_check_in_event(passenger_id, vehicle_id)
            if requested_type == "check_in" and open_check_in is not None:
                if disable_toggle:
                    return {
                        "autoCreated": auto_created,
                        "toggledToCheckout": False,
                        "alreadyOpen": True,
                        "passenger": self._passenger_dict(passenger),
                        "event": self._event_dict(open_check_in),
                        "activeTrip": self._trip_dict(active_trip),
                    }
                trip_id = open_check_in.trip_id
                event_type = "check_out"
            if requested_type == "check_out" and open_check_in is None:
                last = self._last_relevant_event(passenger_id, vehicle_id, active_trip_id)
                return {
                    "autoCreated": auto_created,
                    "toggledToCheckout": False,
                    "alreadyClosed": True,
                    "passenger": self._passenger_dict(passenger),
                    "event": self._event_dict(last) if last else None,
                    "activeTrip": self._trip_dict(active_trip),
                }
            if requested_type == "check_out" and open_check_in is not None:
                trip_id = open_check_in.trip_id
            event = PassengerEvent(
                event_id=_id("evt"),
                passenger_id=passenger_id,
                event_type=event_type,
                vehicle_id=vehicle_id,
                device_id=device["deviceId"],
                trip_id=trip_id,
                occurred_at=_now(),
                lat=payload.get("lat"),
                lng=payload.get("lng"),
                raw_payload=payload.get("raw_payload") or payload.get("rawPayload") or {},
            )
            self.events.append(event)
            return {
                "autoCreated": auto_created,
                "toggledToCheckout": requested_type == "check_in" and event_type == "check_out",
                "passenger": self._passenger_dict(passenger),
                "event": self._event_dict(event),
                "activeTrip": self._trip_dict(active_trip),
            }

    def checkout_trip(self, trip_id: str) -> dict | None:
        with self._lock:
            trip = self.trips.get(trip_id)
            if trip is None:
                return None
            if trip["status"] != "completed":
                trip["status"] = "completed"
                trip["endedAt"] = _now()
                if self._active_trip_for_vehicle(trip["vehicleId"]) is None:
                    self.vehicles[trip["vehicleId"]]["status"] = "stopped"
            created = self._handle_missing_checkouts(trip_id, trip["vehicleId"])
            return {"trip": self._trip_dict(trip), "alarms": [a.to_dict() for a in created]}

    def day_board(self, day: str | None = None, *, enrolled_ids: set[str] | None = None) -> dict:
        with self._lock:
            rows = []
            selected = day or datetime.now(_LOCAL_TZ).date().isoformat()
            for trip in self.trips.values():
                trip_day = _local_date(trip["startedAt"])
                if trip_day != selected:
                    continue
                trip_events = [e for e in self.events if e.trip_id == trip["tripId"]]
                seen = sorted({e.passenger_id for e in trip_events})
                for passenger_id in seen:
                    passenger = self.passengers[passenger_id]
                    p_events = sorted(
                        (e for e in trip_events if e.passenger_id == passenger_id),
                        key=lambda event: event.occurred_at,
                    )
                    check_in = next(
                        (e for e in reversed(p_events) if e.event_type == "check_in"), None
                    )
                    check_out = (
                        p_events[-1]
                        if p_events and p_events[-1].event_type == "check_out"
                        else None
                    )
                    alarm = next(
                        (
                            a
                            for a in self.alarms.values()
                            if a.trip_id == trip["tripId"] and a.passenger_id == passenger_id
                        ),
                        None,
                    )
                    status = "Alarm" if alarm else "OK"
                    if p_events[-1].event_type == "check_in" and trip["status"] != "completed":
                        status = "Still on bus"
                    rows.append(
                        {
                            "date": trip_day,
                            "trip": self._trip_dict(trip),
                            "vehicle": self.vehicles[trip["vehicleId"]],
                            "passenger": self._passenger_dict(
                                passenger, enrolled_ids=enrolled_ids
                            ),
                            "checkInAt": check_in.occurred_at if check_in else "",
                            "checkOutAt": check_out.occurred_at if check_out else "",
                            "status": status,
                            "alarm": alarm.to_dict() if alarm else None,
                        }
                    )
            return {"day": selected, "rows": rows}

    def _handle_missing_checkouts(self, trip_id: str, vehicle_id: str) -> list[PassengerAlarm]:
        open_ids: set[str] = set()
        for event in sorted(
            [e for e in self.events if e.trip_id == trip_id], key=lambda e: e.occurred_at
        ):
            if event.event_type == "check_in":
                open_ids.add(event.passenger_id)
            elif event.event_type == "check_out":
                open_ids.discard(event.passenger_id)

        created = []
        for passenger_id in sorted(open_ids):
            if any(
                a.passenger_id == passenger_id and a.trip_id == trip_id
                for a in self.alarms.values()
            ):
                continue
            passenger = self.passengers[passenger_id]
            alarm = PassengerAlarm(
                alarm_id=_id("alarm"),
                passenger_id=passenger_id,
                trip_id=trip_id,
                vehicle_id=vehicle_id,
                alarm_type="missing_checkout",
                message=(
                    f"{passenger.full_name} van dang check-in tren xe "
                    f"{self.vehicles[vehicle_id]['plateNumber']} khi chuyen ket thuc."
                ),
                created_at=_now(),
            )
            notify_contacts = [
                c
                for c in self.contacts.get(passenger_id, [])
                if c.status == "active" and c.phone and c.enable_notification
            ]
            message_contacts = [
                c
                for c in self.contacts.get(passenger_id, [])
                if c.status == "active" and c.phone and c.enable_messaging
            ]
            alarm.notification_sent = bool(notify_contacts)
            alarm.sms_sent = bool(message_contacts)
            alarm.zalo_sent = bool(message_contacts)
            alarm.notified_at = _now() if notify_contacts or message_contacts else ""
            self.alarms[alarm.alarm_id] = alarm
            for contact in notify_contacts:
                self.notifications.insert(
                    0,
                    {
                        "notificationId": _id("noti"),
                        "type": "passenger_missing_checkout",
                        "title": "Passenger missing check-out",
                        "body": alarm.message,
                        "data": {
                            "passenger_id": passenger_id,
                            "trip_id": trip_id,
                            "vehicle_id": vehicle_id,
                            "passenger_alarm_id": alarm.alarm_id,
                            "contact_id": contact.contact_id,
                            "business_id": passenger.business_id,
                        },
                        "createdAt": _now(),
                        "read": False,
                    },
                )
            created.append(alarm)
        return created

    def _active_trip_for_vehicle(self, vehicle_id: str) -> dict | None:
        return next(
            (
                t
                for t in self.trips.values()
                if t["vehicleId"] == vehicle_id and t["status"] == "active"
            ),
            None,
        )

    def _open_check_in_event(
        self, passenger_id: str, vehicle_id: str
    ) -> PassengerEvent | None:
        relevant = [
            e
            for e in self.events
            if (
                e.passenger_id == passenger_id
                and e.vehicle_id == vehicle_id
            )
        ]
        if not relevant:
            return None
        last = relevant[-1]
        return last if last.event_type == "check_in" else None

    def _last_relevant_event(
        self, passenger_id: str, vehicle_id: str, trip_id: str | None
    ) -> PassengerEvent | None:
        relevant = [
            e
            for e in self.events
            if (
                e.passenger_id == passenger_id
                and e.vehicle_id == vehicle_id
                and e.trip_id == trip_id
            )
        ]
        return relevant[-1] if relevant else None

    def _passenger_dict(
        self,
        passenger: Passenger,
        *,
        enrolled_ids: set[str] | None = None,
        media: list[dict] | None = None,
    ) -> dict:
        vehicle = self.vehicles.get(passenger.vehicle_id or "")
        return passenger.to_dict(
            vehicle=vehicle,
            contacts=self.contacts.get(passenger.passenger_id, []),
            enrolled=passenger.passenger_id in enrolled_ids if enrolled_ids is not None else False,
            media=media,
        )

    def _event_dict(self, event: PassengerEvent) -> dict:
        passenger = self.passengers.get(event.passenger_id)
        return event.to_dict(
            passenger=passenger,
            vehicle=self.vehicles.get(event.vehicle_id),
            device=next(
                (d for d in self.devices.values() if d["deviceId"] == event.device_id),
                None,
            ),
            trip=self._trip_dict(self.trips[event.trip_id]) if event.trip_id else None,
        )

    def _trip_dict(self, trip: dict | None) -> dict | None:
        if trip is None:
            return None
        data = dict(trip)
        data["vehicle"] = self.vehicles.get(trip["vehicleId"])
        return data
