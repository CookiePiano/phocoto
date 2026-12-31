//! Small building blocks shared by all screens.

use iced::advanced::widget::{Operation, Tree};
use iced::advanced::{Clipboard, Layout, Shell, Widget, layout, overlay, renderer};
use iced::widget::{Button, button, column, container, row, space, text, tooltip};
use iced::{Center, Element, Event, Fill, Length, Rectangle, Size, Theme, Vector, mouse};

use crate::icon::{Icon, icon};
use crate::style::{self, Activity};

/// Edge length of a square icon button.
const ICON_BUTTON: f32 = 34.0;

/// Adds an explanation that appears under the cursor.
pub(crate) fn hint<'a, M: 'a>(
    content: impl Into<Element<'a, M>>,
    explanation: &'a str,
) -> Element<'a, M> {
    tooltip(
        content,
        container(text(explanation).size(12))
            .padding([5, 9])
            .style(style::tooltip),
        tooltip::Position::Bottom,
    )
    .gap(4)
    .into()
}

/// A square button that only shows an icon.
pub(crate) fn icon_button<'a, M: Clone + 'a>(
    symbol: Icon,
    explanation: &'a str,
    message: Option<M>,
) -> Element<'a, M> {
    hint(
        button(container(icon(symbol, 18.0)).center(Fill))
            .width(ICON_BUTTON)
            .height(ICON_BUTTON)
            .padding(0)
            .style(style::quiet)
            .on_press_maybe(message),
        explanation,
    )
}

/// Like [`icon_button`], but stays highlighted while its function is active.
pub(crate) fn icon_toggle<'a, M: Clone + 'a>(
    symbol: Icon,
    explanation: &'a str,
    message: M,
    active: Activity,
) -> Element<'a, M> {
    hint(
        button(container(icon(symbol, 18.0)).center(Fill))
            .width(ICON_BUTTON)
            .height(ICON_BUTTON)
            .padding(0)
            .style(style::choice(active))
            .on_press(message),
        explanation,
    )
}

/// A button with an icon and a label.
pub(crate) fn labelled<'a, M: Clone + 'a>(symbol: Icon, label: &'a str) -> Button<'a, M> {
    button(
        row![icon(symbol, 16.0), text(label).font(style::MEDIUM)]
            .spacing(8)
            .align_y(Center),
    )
    .padding([8, 14])
}

/// A full width button with a centred label.
pub(crate) fn wide<'a, M: Clone + 'a>(label: &'a str) -> Button<'a, M> {
    button(text(label).font(style::MEDIUM).width(Fill).align_x(Center))
        .width(Fill)
        .padding([9, 12])
}

/// The heading of a group of controls.
pub(crate) fn heading(label: &str) -> iced::widget::Text<'_> {
    text(label).size(12).font(style::MEDIUM).style(style::muted)
}

/// A thin line across the available width.
pub(crate) fn separator<'a, M: 'a>() -> Element<'a, M> {
    container(space().width(Fill).height(1))
        .style(style::line)
        .into()
}

/// A thin line across the available height.
pub(crate) fn divider<'a, M: 'a>() -> Element<'a, M> {
    container(space().width(1).height(Fill))
        .style(style::line)
        .into()
}

/// A centred message with an icon, for areas that have nothing to show.
pub(crate) fn notice<'a, M: 'a>(
    symbol: Icon,
    title: &'a str,
    explanation: &'a str,
) -> Element<'a, M> {
    container(
        column![
            icon(symbol, 36.0).style(style::muted),
            text(title).size(17).font(style::BOLD),
            text(explanation).style(style::muted).align_x(Center),
        ]
        .spacing(10)
        .align_x(Center)
        .max_width(420),
    )
    .center(Fill)
    .padding(24)
    .into()
}

/// Pushes the following widgets to the other side.
pub(crate) fn filler() -> iced::widget::Space {
    space().width(Length::Fill)
}

/// Whether pointer and keyboard events reach a wrapped widget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Input {
    Active,
    Blocked,
}

/// Keeps a widget visible and stateful while optionally ignoring input events.
pub(crate) fn gate<'a, M: 'a>(content: impl Into<Element<'a, M>>, input: Input) -> Element<'a, M> {
    Element::new(Gate {
        content: content.into(),
        input,
    })
}

struct Gate<'a, M> {
    content: Element<'a, M>,
    input: Input,
}

impl<M> Widget<M, Theme, iced::Renderer> for Gate<'_, M> {
    fn size(&self) -> Size<Length> {
        self.content.as_widget().size()
    }

    fn size_hint(&self) -> Size<Length> {
        self.content.as_widget().size_hint()
    }

    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.content)]
    }

    fn diff(&self, tree: &mut Tree) {
        tree.diff_children(std::slice::from_ref(&self.content));
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &iced::Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        self.content
            .as_widget_mut()
            .layout(&mut tree.children[0], renderer, limits)
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut iced::Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let cursor = match self.input {
            Input::Active => cursor,
            Input::Blocked => mouse::Cursor::Unavailable,
        };
        self.content.as_widget().draw(
            &tree.children[0],
            renderer,
            theme,
            style,
            layout,
            cursor,
            viewport,
        );
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &iced::Renderer,
        operation: &mut dyn Operation,
    ) {
        self.content
            .as_widget_mut()
            .operate(&mut tree.children[0], layout, renderer, operation);
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        renderer: &iced::Renderer,
        clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, M>,
        viewport: &Rectangle,
    ) {
        if self.input == Input::Blocked && !matches!(event, Event::Window(_)) {
            return;
        }
        self.content.as_widget_mut().update(
            &mut tree.children[0],
            event,
            layout,
            cursor,
            renderer,
            clipboard,
            shell,
            viewport,
        );
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &iced::Renderer,
    ) -> mouse::Interaction {
        if self.input == Input::Blocked {
            return mouse::Interaction::None;
        }
        self.content.as_widget().mouse_interaction(
            &tree.children[0],
            layout,
            cursor,
            viewport,
            renderer,
        )
    }

    fn overlay<'a>(
        &'a mut self,
        tree: &'a mut Tree,
        layout: Layout<'a>,
        renderer: &iced::Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'a, M, Theme, iced::Renderer>> {
        if self.input == Input::Blocked {
            return None;
        }
        self.content.as_widget_mut().overlay(
            &mut tree.children[0],
            layout,
            renderer,
            viewport,
            translation,
        )
    }
}
