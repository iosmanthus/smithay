//! Drags between clients in the same process: what the drag source hears about the target.
//! Client 0 presses on its surface and starts a drag; the compositor moves the pointer onto the
//! surface of client 1 and off it again.

use std::io::ErrorKind;
use std::os::unix::net::UnixStream;
use std::sync::Arc;

use wayland_client::backend::WaylandError;
use wayland_client::protocol::{
    wl_callback, wl_compositor, wl_data_device, wl_data_device_manager, wl_data_offer, wl_data_source,
    wl_pointer, wl_registry, wl_seat, wl_surface,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum, event_created_child};
use wayland_server::backend::{ClientData, ClientId, DisconnectReason};
use wayland_server::protocol::wl_surface::WlSurface;
use wayland_server::{Client, Display, DisplayHandle};

use super::{DataDeviceHandler, DataDeviceState, WaylandDndGrabHandler};
use crate::backend::input::{ButtonState, InputTime};
use crate::input::dnd::{DnDGrab, DndGrabHandler, GrabType, Source};
use crate::input::pointer::{ButtonEvent, Focus, MotionEvent, PointerHandle};
use crate::input::{Seat, SeatHandler, SeatState};
use crate::utils::{SERIAL_COUNTER, Serial};
use crate::wayland::compositor::{CompositorClientState, CompositorHandler, CompositorState};
use crate::wayland::selection::SelectionHandler;

const TEXT: &str = "text/plain;charset=utf-8";
const BTN_LEFT: u32 = 0x110;

struct State {
    dh: DisplayHandle,
    compositor: CompositorState,
    seat_state: SeatState<State>,
    data_device: DataDeviceState,
    surfaces: Vec<WlSurface>,
}

impl SeatHandler for State {
    type KeyboardFocus = WlSurface;
    type PointerFocus = WlSurface;
    type TouchFocus = WlSurface;

    fn seat_state(&mut self) -> &mut SeatState<Self> {
        &mut self.seat_state
    }
}

impl SelectionHandler for State {
    type SelectionUserData = ();
}

// The seat's focus types are surfaces, which need these.
impl CompositorHandler for State {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        &client.get_data::<TestClientData>().unwrap().compositor
    }

    fn new_surface(&mut self, surface: &WlSurface) {
        self.surfaces.push(surface.clone());
    }

    fn commit(&mut self, _surface: &WlSurface) {}
}

impl crate::wayland::pointer_constraints::PointerConstraintsHandler for State {}

impl WaylandDndGrabHandler for State {
    fn dnd_requested<S: Source>(
        &mut self,
        source: S,
        _icon: Option<WlSurface>,
        seat: Seat<Self>,
        serial: Serial,
        _type_: GrabType,
    ) {
        let pointer = seat.get_pointer().unwrap();
        let start_data = pointer.grab_start_data().unwrap();
        let grab = DnDGrab::new_pointer(&self.dh, start_data, source, seat);
        pointer.set_grab(self, grab, serial, Focus::Keep);
    }
}

impl DndGrabHandler for State {}

impl DataDeviceHandler for State {
    fn data_device_state(&mut self) -> &mut DataDeviceState {
        &mut self.data_device
    }
}

crate::delegate_dispatch2!(State);

#[derive(Default)]
struct TestClientData {
    compositor: CompositorClientState,
}

impl ClientData for TestClientData {
    fn initialized(&self, _client_id: ClientId) {}
    fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {}
}

#[derive(Default)]
struct App {
    seat: Option<wl_seat::WlSeat>,
    compositor: Option<wl_compositor::WlCompositor>,
    data_device_manager: Option<wl_data_device_manager::WlDataDeviceManager>,
    /// The version to bind `wl_data_device_manager` at.
    data_device_version: u32,
    pointer: Option<wl_pointer::WlPointer>,
    /// The serial of the last `wl_pointer.button`.
    button_serial: Option<u32>,
    /// The offer of the last `wl_data_device.enter`, with its serial.
    drag: Option<(wl_data_offer::WlDataOffer, u32)>,
    /// `wl_data_source.target` events of this client's sources.
    targets: Vec<Option<String>>,
    /// `wl_data_source.action` events of this client's sources.
    actions: usize,
    /// Whether this client's drag source was cancelled.
    cancelled: bool,
    synced: u32,
}

struct TestClient {
    connection: Connection,
    queue: EventQueue<App>,
    app: App,
    surface: Option<wl_surface::WlSurface>,
}

struct Fixture {
    display: Display<State>,
    state: State,
    pointer: PointerHandle<State>,
    clients: Vec<TestClient>,
}

impl Fixture {
    fn new() -> Self {
        let display = Display::<State>::new().unwrap();
        let dh = display.handle();
        let mut seat_state = SeatState::new();
        let mut seat = seat_state.new_wl_seat(&dh, "seat");
        let pointer = seat.add_pointer();
        let state = State {
            dh: dh.clone(),
            compositor: CompositorState::new::<State>(&dh),
            seat_state,
            data_device: DataDeviceState::new::<State>(&dh),
            surfaces: Vec::new(),
        };
        Self {
            display,
            state,
            pointer,
            clients: Vec::new(),
        }
    }

    /// A connected client with a surface and a data device, with `wl_data_device_manager` bound
    /// at `version`.
    fn add_client(&mut self, version: u32) -> usize {
        let (server, client) = UnixStream::pair().unwrap();
        client.set_nonblocking(true).unwrap();
        self.display
            .handle()
            .insert_client(server, Arc::new(TestClientData::default()))
            .unwrap();
        let connection = Connection::from_socket(client).unwrap();
        let queue = connection.new_event_queue();
        connection.display().get_registry(&queue.handle(), ());
        self.clients.push(TestClient {
            connection,
            queue,
            app: App {
                data_device_version: version,
                ..App::default()
            },
            surface: None,
        });
        let index = self.clients.len() - 1;
        self.roundtrip(index);
        self.roundtrip(index);
        let client = &mut self.clients[index];
        let qh = client.queue.handle();
        client.surface = Some(client.app.compositor.as_ref().unwrap().create_surface(&qh, ()));
        let seat = client.app.seat.clone().unwrap();
        client
            .app
            .data_device_manager
            .as_ref()
            .unwrap()
            .get_data_device(&seat, &qh, ());
        self.roundtrip(index);
        index
    }

    /// Exchange messages until the server has handled everything client `index` sent.
    fn roundtrip(&mut self, index: usize) {
        let target = self.clients[index].app.synced + 1;
        let qh = self.clients[index].queue.handle();
        self.clients[index].connection.display().sync(&qh, ());
        for _ in 0..100 {
            self.clients[index].connection.flush().unwrap();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            let client = &mut self.clients[index];
            if let Some(guard) = client.connection.prepare_read() {
                match guard.read() {
                    Ok(_) => {}
                    Err(WaylandError::Io(err)) if err.kind() == ErrorKind::WouldBlock => {}
                    Err(err) => panic!("client {index}: {err}"),
                }
            }
            client.queue.dispatch_pending(&mut client.app).unwrap();
            if client.app.synced >= target {
                return;
            }
        }
        panic!("client {index} did not sync");
    }

    /// Two passes, so that what one client sent reaches every other client.
    fn roundtrip_all(&mut self) {
        for _ in 0..2 {
            for index in 0..self.clients.len() {
                self.roundtrip(index);
            }
        }
    }

    /// The compositor moves the pointer onto client `index`'s surface, or off all surfaces.
    fn move_pointer(&mut self, index: Option<usize>) {
        let focus = index.map(|index| {
            (
                self.state.surfaces[index].clone(),
                (100.0 * index as f64, 0.0).into(),
            )
        });
        let x = index.map_or(-50.0, |index| 100.0 * index as f64 + 5.0);
        self.pointer.motion(
            &mut self.state,
            focus,
            &MotionEvent {
                location: (x, 5.0).into(),
                serial: SERIAL_COUNTER.next_serial(),
                time: InputTime::from_millis(0),
            },
        );
        self.pointer.frame(&mut self.state);
        self.roundtrip_all();
    }

    /// Client 0 presses on its surface and starts a drag offering `TEXT`.
    fn start_drag(&mut self) -> wl_data_source::WlDataSource {
        self.move_pointer(Some(0));
        self.pointer.button(
            &mut self.state,
            &ButtonEvent {
                button: BTN_LEFT,
                state: ButtonState::Pressed,
                serial: SERIAL_COUNTER.next_serial(),
                time: InputTime::from_millis(0),
            },
        );
        self.pointer.frame(&mut self.state);
        self.roundtrip(0);
        let client = &mut self.clients[0];
        let qh = client.queue.handle();
        let manager = client.app.data_device_manager.clone().unwrap();
        let source = manager.create_data_source(&qh, ());
        source.offer(TEXT.into());
        if manager.version() >= 3 {
            source.set_actions(wl_data_device_manager::DndAction::Copy);
        }
        let seat = client.app.seat.clone().unwrap();
        let device = manager.get_data_device(&seat, &qh, ());
        device.start_drag(
            Some(&source),
            client.surface.as_ref().unwrap(),
            None,
            client.app.button_serial.expect("no button serial"),
        );
        self.roundtrip(0);
        source
    }

    /// The compositor releases the button: the drag ends.
    fn release(&mut self) {
        self.pointer.button(
            &mut self.state,
            &ButtonEvent {
                button: BTN_LEFT,
                state: ButtonState::Released,
                serial: SERIAL_COUNTER.next_serial(),
                time: InputTime::from_millis(0),
            },
        );
        self.pointer.frame(&mut self.state);
        self.roundtrip_all();
    }

    /// The offer that client `index` got with the last `wl_data_device.enter`.
    fn drag_offer(&self, index: usize) -> (wl_data_offer::WlDataOffer, u32) {
        self.clients[index].app.drag.clone().expect("no drag offer")
    }
}

#[test]
fn the_source_hears_what_the_target_accepts() {
    let mut f = Fixture::new();
    f.add_client(3);
    f.add_client(3);
    let _source = f.start_drag();

    f.move_pointer(Some(1));
    let (offer, serial) = f.drag_offer(1);
    offer.accept(serial, Some(TEXT.into()));
    f.roundtrip_all();
    offer.accept(serial, None);
    f.roundtrip_all();
    offer.accept(serial, Some(TEXT.into()));
    f.roundtrip_all();
    // Off the target: it accepts nothing any more.
    f.move_pointer(None);

    assert_eq!(
        f.clients[0].app.targets,
        [Some(TEXT.to_owned()), None, Some(TEXT.to_owned()), None]
    );
}

#[test]
fn a_type_the_source_does_not_offer_is_no_acceptance() {
    let mut f = Fixture::new();
    f.add_client(3);
    f.add_client(3);
    let _source = f.start_drag();

    f.move_pointer(Some(1));
    let (offer, serial) = f.drag_offer(1);
    offer.accept(serial, Some("image/png".into()));
    f.roundtrip_all();

    assert_eq!(f.clients[0].app.targets, [None]);
}

#[test]
fn a_version_2_source_gets_no_action_events() {
    let mut f = Fixture::new();
    f.add_client(2);
    f.add_client(3);
    let _source = f.start_drag();

    f.move_pointer(Some(1));
    f.move_pointer(None);

    // `action` is since version 3; sending it would be a protocol error.
    assert_eq!(f.clients[0].app.actions, 0);
    assert!(f.clients[0].connection.protocol_error().is_none());
}

#[test]
fn a_drop_on_a_target_that_accepted_nothing_is_cancelled() {
    let mut f = Fixture::new();
    f.add_client(3);
    f.add_client(3);
    let _source = f.start_drag();

    f.move_pointer(Some(1));
    let (offer, _) = f.drag_offer(1);
    // Actions, but no accepted type.
    offer.set_actions(
        wl_data_device_manager::DndAction::Copy,
        wl_data_device_manager::DndAction::Copy,
    );
    f.roundtrip_all();
    f.release();

    assert!(f.clients[0].app.cancelled);
}

#[test]
fn a_drop_on_a_target_that_accepted_a_type_is_performed() {
    let mut f = Fixture::new();
    f.add_client(3);
    f.add_client(3);
    let _source = f.start_drag();

    f.move_pointer(Some(1));
    let (offer, serial) = f.drag_offer(1);
    offer.accept(serial, Some(TEXT.into()));
    offer.set_actions(
        wl_data_device_manager::DndAction::Copy,
        wl_data_device_manager::DndAction::Copy,
    );
    f.roundtrip_all();
    f.release();

    assert!(!f.clients[0].app.cancelled);
}

impl Dispatch<wl_registry::WlRegistry, ()> for App {
    fn event(
        app: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global { name, interface, .. } = event {
            match interface.as_str() {
                "wl_seat" => app.seat = Some(registry.bind(name, 1, qh, ())),
                "wl_compositor" => app.compositor = Some(registry.bind(name, 1, qh, ())),
                "wl_data_device_manager" => {
                    app.data_device_manager = Some(registry.bind(name, app.data_device_version, qh, ()))
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_callback::WlCallback, ()> for App {
    fn event(
        app: &mut Self,
        _: &wl_callback::WlCallback,
        _: wl_callback::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        app.synced += 1;
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for App {
    fn event(
        app: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(capabilities),
        } = event
        {
            if capabilities.contains(wl_seat::Capability::Pointer) && app.pointer.is_none() {
                app.pointer = Some(seat.get_pointer(qh, ()));
            }
        }
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for App {
    fn event(
        app: &mut Self,
        _: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_pointer::Event::Button { serial, .. } = event {
            app.button_serial = Some(serial);
        }
    }
}

impl Dispatch<wl_data_device::WlDataDevice, ()> for App {
    fn event(
        app: &mut Self,
        _: &wl_data_device::WlDataDevice,
        event: wl_data_device::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_data_device::Event::Enter { serial, id, .. } = event {
            app.drag = id.map(|offer| (offer, serial));
        }
    }

    event_created_child!(App, wl_data_device::WlDataDevice, [
        wl_data_device::EVT_DATA_OFFER_OPCODE => (wl_data_offer::WlDataOffer, ()),
    ]);
}

impl Dispatch<wl_data_source::WlDataSource, ()> for App {
    fn event(
        app: &mut Self,
        _: &wl_data_source::WlDataSource,
        event: wl_data_source::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_data_source::Event::Target { mime_type } => app.targets.push(mime_type),
            wl_data_source::Event::Action { .. } => app.actions += 1,
            wl_data_source::Event::Cancelled => app.cancelled = true,
            _ => {}
        }
    }
}

/// Objects whose events these tests ignore.
macro_rules! ignore_events {
    ($($proxy:ty),* $(,)?) => {
        $(
            impl Dispatch<$proxy, ()> for App {
                fn event(_: &mut Self, _: &$proxy, _: <$proxy as wayland_client::Proxy>::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
            }
        )*
    };
}

ignore_events!(
    wl_compositor::WlCompositor,
    wl_surface::WlSurface,
    wl_data_device_manager::WlDataDeviceManager,
    wl_data_offer::WlDataOffer,
);
